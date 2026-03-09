"""
/query — Agentic RAG chat endpoint.

Accepts a natural-language question and returns a grounded answer produced
by the NexusAgent pipeline (hybrid retrieval → re-rank → LLM generation).
"""

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.schemas.query import QueryRequest, QueryResponse
from engine.agent import NexusAgent, AgentState

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["Query"])


def _get_agent() -> NexusAgent:
    """
    Dependency injector — resolves the shared NexusAgent from the app state.
    Populated during application startup in ``app/main.py``.
    """
    from app.main import app  # local import to avoid circular reference

    agent: NexusAgent | None = getattr(app.state, "agent", None)
    if agent is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent not initialised. Check startup logs.",
        )
    return agent


@router.post(
    "/",
    response_model=QueryResponse,
    summary="Submit a knowledge query",
    description=(
        "Routes the query through the agentic RAG pipeline: "
        "query classification → hybrid retrieval → cross-encoder re-ranking → LLM generation."
    ),
)
async def query_endpoint(
    body: QueryRequest,
    agent: Annotated[NexusAgent, Depends(_get_agent)],
) -> QueryResponse:
    """
    Execute the agentic RAG pipeline and return a grounded answer.

    - **query**: Natural-language question.
    - **top_k**: Max context chunks to consider (1–20, default 5).
    """
    logger.info("POST /query | query=%.120s top_k=%d", body.query, body.top_k)

    try:
        # Run the LangGraph agent (synchronous under asyncio via threadpool
        # if needed; wrap in run_in_executor for heavy I/O in production).
        initial_state: AgentState = {
            "messages": [],
            "query": body.query,
            "retrieved_docs": [],
            "route": "retrieval",
            "answer": "",
        }
        final_state: AgentState = agent._graph.invoke(initial_state)

        sources = list(
            {
                doc.metadata.get("source", "unknown")
                for doc in final_state.get("retrieved_docs", [])
            }
        )

        return QueryResponse(
            answer=final_state["answer"],
            route=final_state["route"],
            sources=sources,
        )

    except Exception as exc:
        logger.exception("Unhandled error in /query: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An internal error occurred. Please try again.",
        ) from exc
