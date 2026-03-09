"""
NexusAgent — Agentic RAG Pipeline (LangGraph)

Decision Flow
─────────────
User Query
    │
    ▼
[grade_query] ─── Is the query domain-specific?
    │                       │
   Yes                      No
    │                       │
    ▼                       ▼
[retrieve]           [direct_llm_response]
    │
    ▼
[grade_documents] ─── Are retrieved docs relevant?
    │                       │
   Yes                      No
    │                       │
    ▼                       ▼
[generate]           [direct_llm_response]
    │
    ▼
 Answer

The agent uses a StateGraph from LangGraph to implement the above flow.
Each node is a typed Python function. Conditional edges embody the
routing logic, keeping control-flow explicit and auditable.
"""

import logging
import os
from typing import Annotated, List, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from engine.retriever import HybridRetriever

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_ROUTER_SYSTEM = """You are a query classifier for a corporate knowledge base.
Classify the user query as either:
- "retrieval"  → the query is domain-specific and likely answerable from documents
- "general"    → the query is general-purpose or conversational

Respond with ONLY one of the two labels."""

_RELEVANCE_SYSTEM = """You are a document relevance grader.
Given a user query and a retrieved document excerpt, respond with ONLY:
- "relevant"   → the excerpt contains information useful for answering the query
- "irrelevant" → the excerpt does not help answer the query"""

_GENERATION_SYSTEM = """You are NexusRAG, an expert enterprise knowledge assistant.
Answer the user's question using ONLY the provided context.
If the context is insufficient, clearly state that.
Cite your sources using the document metadata when available.
Be concise, accurate, and professional."""

_DIRECT_SYSTEM = """You are NexusRAG, a helpful enterprise AI assistant.
Answer the user's question directly and concisely."""

# ---------------------------------------------------------------------------
# State Definition
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """Shared mutable state threaded through every LangGraph node."""

    messages: Annotated[List[BaseMessage], add_messages]
    query: str
    retrieved_docs: List[Document]
    route: Literal["retrieval", "general"]
    answer: str


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class NexusAgent:
    """
    Orchestrates the agentic RAG pipeline via a LangGraph StateGraph.

    Parameters
    ----------
    retriever : HybridRetriever
        Configured hybrid retriever (semantic + BM25 + re-ranking).
    llm_model : str
        OpenAI chat model name (e.g. ``gpt-4o-mini``).
    temperature : float
        Sampling temperature for generation (0.0 = deterministic).
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_model: str = "gpt-4o-mini",
        temperature: float = 0.0,
    ) -> None:
        self._retriever = retriever
        self._llm = ChatOpenAI(model=llm_model, temperature=temperature)
        self._graph = self._build_graph()
        logger.info("NexusAgent initialised | model=%s", llm_model)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def run(self, query: str) -> str:
        """
        Execute the agentic pipeline for *query* and return the answer.

        Parameters
        ----------
        query : str
            User's natural-language question.

        Returns
        -------
        str
            Final generated answer.
        """
        logger.info("Agent invoked | query=%.120s", query)
        initial_state: AgentState = {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "retrieved_docs": [],
            "route": "retrieval",
            "answer": "",
        }
        final_state = self._graph.invoke(initial_state)
        logger.info("Agent completed | answer_len=%d", len(final_state["answer"]))
        return final_state["answer"]

    # ------------------------------------------------------------------
    # Graph Construction
    # ------------------------------------------------------------------

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AgentState)

        # Register nodes
        graph.add_node("grade_query", self._node_grade_query)
        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("grade_documents", self._node_grade_documents)
        graph.add_node("generate", self._node_generate)
        graph.add_node("direct_llm_response", self._node_direct_llm_response)

        # Entry point
        graph.add_edge(START, "grade_query")

        # Route after classification
        graph.add_conditional_edges(
            "grade_query",
            self._route_after_grading,
            {
                "retrieval": "retrieve",
                "general": "direct_llm_response",
            },
        )

        # After retrieval, grade document relevance
        graph.add_edge("retrieve", "grade_documents")

        # Route based on doc relevance
        graph.add_conditional_edges(
            "grade_documents",
            self._route_after_doc_grading,
            {
                "relevant": "generate",
                "irrelevant": "direct_llm_response",
            },
        )

        # Terminal nodes
        graph.add_edge("generate", END)
        graph.add_edge("direct_llm_response", END)

        return graph.compile()

    # ------------------------------------------------------------------
    # Node implementations
    # ------------------------------------------------------------------

    def _node_grade_query(self, state: AgentState) -> AgentState:
        """Classify the query as 'retrieval' or 'general'."""
        logger.debug("Node: grade_query | query=%.80s", state["query"])
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=_ROUTER_SYSTEM),
                HumanMessage(content=state["query"]),
            ]
        )
        chain = prompt | self._llm | StrOutputParser()
        raw = chain.invoke({}).strip().lower()
        route: Literal["retrieval", "general"] = (
            "retrieval" if "retrieval" in raw else "general"
        )
        logger.info("Query graded as: %s", route)
        return {**state, "route": route}

    def _node_retrieve(self, state: AgentState) -> AgentState:
        """Execute hybrid retrieval + re-ranking."""
        logger.debug("Node: retrieve")
        docs = self._retriever.retrieve(state["query"])
        logger.info("Retrieved %d documents.", len(docs))
        return {**state, "retrieved_docs": docs}

    def _node_grade_documents(self, state: AgentState) -> AgentState:
        """
        Filter retrieved documents by relevance.

        Each document is independently graded by the LLM.  Only documents
        labelled "relevant" are retained in state for generation.
        """
        logger.debug("Node: grade_documents | candidates=%d", len(state["retrieved_docs"]))
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=_RELEVANCE_SYSTEM),
                HumanMessage(
                    content=(
                        "Query: {query}\n\n"
                        "Document excerpt:\n{excerpt}"
                    )
                ),
            ]
        )
        chain = prompt | self._llm | StrOutputParser()

        relevant: List[Document] = []
        for doc in state["retrieved_docs"]:
            grade = chain.invoke(
                {"query": state["query"], "excerpt": doc.page_content[:800]}
            ).strip().lower()
            if "relevant" in grade:
                relevant.append(doc)

        logger.info(
            "Document grading: %d/%d marked relevant.",
            len(relevant),
            len(state["retrieved_docs"]),
        )
        return {**state, "retrieved_docs": relevant}

    def _node_generate(self, state: AgentState) -> AgentState:
        """Generate the final answer from retrieved context."""
        logger.debug("Node: generate | context_docs=%d", len(state["retrieved_docs"]))
        context = "\n\n---\n\n".join(
            [
                f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.page_content}"
                for doc in state["retrieved_docs"]
            ]
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=_GENERATION_SYSTEM),
                HumanMessage(
                    content=f"Context:\n{context}\n\nQuestion: {state['query']}"
                ),
            ]
        )
        chain = prompt | self._llm | StrOutputParser()
        answer = chain.invoke({})
        return {**state, "answer": answer, "messages": [AIMessage(content=answer)]}

    def _node_direct_llm_response(self, state: AgentState) -> AgentState:
        """Generate a direct LLM response (no retrieval context)."""
        logger.debug("Node: direct_llm_response")
        prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=_DIRECT_SYSTEM),
                HumanMessage(content=state["query"]),
            ]
        )
        chain = prompt | self._llm | StrOutputParser()
        answer = chain.invoke({})
        return {**state, "answer": answer, "messages": [AIMessage(content=answer)]}

    # ------------------------------------------------------------------
    # Edge routing functions
    # ------------------------------------------------------------------

    @staticmethod
    def _route_after_grading(
        state: AgentState,
    ) -> Literal["retrieval", "general"]:
        return state["route"]

    @staticmethod
    def _route_after_doc_grading(
        state: AgentState,
    ) -> Literal["relevant", "irrelevant"]:
        return "relevant" if state["retrieved_docs"] else "irrelevant"
