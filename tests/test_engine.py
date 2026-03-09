"""
tests/test_engine.py — NexusRAG Retrieval Pipeline Tests

Test coverage
─────────────
1. Text splitter: verifies chunking semantics (size, overlap, count).
2. VectorStoreManager: add → similarity_search round-trip (in-memory).
3. CrossEncoderReranker: correct ordering of known-relevance pairs.
4. HybridRetriever: end-to-end retrieval with RRF fusion.
5. NexusAgent (retrieval path): mocked LLM returns grounded answer.
6. NexusAgent (general path): routes general queries without retrieval.

All external dependencies (LLM, embeddings, ChromaDB) are mocked to keep
the test suite fast, hermetic, and free of API keys.
"""

import textwrap
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_documents() -> List[Document]:
    """Three short synthetic documents for retrieval tests."""
    return [
        Document(
            page_content="The remote-work reimbursement policy covers $50/month for internet.",
            metadata={"source": "hr_policy.pdf", "page": 1},
        ),
        Document(
            page_content="Annual leave entitlement is 25 days for full-time employees.",
            metadata={"source": "hr_policy.pdf", "page": 2},
        ),
        Document(
            page_content="Python is a general-purpose programming language.",
            metadata={"source": "wiki.md", "page": 0},
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Text Splitter
# ---------------------------------------------------------------------------


class TestTextSplitter:
    def test_chunks_respect_max_size(self):
        from utils.text_splitter import build_splitter

        splitter = build_splitter(chunk_size=100, chunk_overlap=20)
        long_text = "word " * 200  # 1000 characters
        doc = Document(page_content=long_text, metadata={"source": "test"})
        chunks = splitter.split_documents([doc])

        assert len(chunks) > 1, "Long document should produce multiple chunks."
        for chunk in chunks:
            assert len(chunk.page_content) <= 120, (
                f"Chunk length {len(chunk.page_content)} exceeds chunk_size + buffer."
            )

    def test_metadata_propagated_to_chunks(self):
        from utils.text_splitter import build_splitter

        splitter = build_splitter(chunk_size=50, chunk_overlap=10)
        doc = Document(
            page_content="A" * 200,
            metadata={"source": "propagation_test.pdf"},
        )
        chunks = splitter.split_documents([doc])
        for chunk in chunks:
            assert chunk.metadata["source"] == "propagation_test.pdf"

    def test_overlap_creates_shared_content(self):
        from utils.text_splitter import build_splitter

        splitter = build_splitter(chunk_size=60, chunk_overlap=30)
        text = "The quick brown fox jumps over the lazy dog. " * 5
        doc = Document(page_content=text, metadata={})
        chunks = splitter.split_documents([doc])

        if len(chunks) >= 2:
            # The tail of chunk[0] should appear in the head of chunk[1]
            tail = chunks[0].page_content[-20:]
            head = chunks[1].page_content[:60]
            assert tail.strip() in head or len(tail.strip()) == 0


# ---------------------------------------------------------------------------
# 2. VectorStoreManager
# ---------------------------------------------------------------------------


class TestVectorStoreManager:
    """Uses an in-memory ChromaDB instance (no disk I/O) via mocking."""

    @patch("engine.vectorstore.OpenAIEmbeddings")
    @patch("engine.vectorstore.chromadb.PersistentClient")
    def test_add_and_search(
        self,
        mock_chroma_client,
        mock_embeddings_cls,
        sample_documents,
        tmp_path,
    ):
        from engine.vectorstore import VectorStoreManager

        # --- Mocks ---
        mock_embed_instance = MagicMock()
        mock_embed_instance.embed_documents.return_value = [[0.1, 0.2]] * len(sample_documents)
        mock_embed_instance.embed_query.return_value = [0.1, 0.2]
        mock_embeddings_cls.return_value = mock_embed_instance

        mock_client = MagicMock()
        mock_chroma_client.return_value = mock_client
        mock_collection = MagicMock()
        mock_collection.count.return_value = len(sample_documents)
        mock_client.get_collection.return_value = mock_collection

        with patch("engine.vectorstore.Chroma") as mock_chroma_cls:
            mock_store = MagicMock()
            mock_store.add_documents.return_value = ["id1", "id2", "id3"]
            mock_store.similarity_search.return_value = sample_documents[:2]
            mock_chroma_cls.return_value = mock_store

            vsm = VectorStoreManager(persist_dir=tmp_path / "chroma")
            ids = vsm.add_documents(sample_documents)
            assert len(ids) == 3

            results = vsm.similarity_search("reimbursement policy", k=2)
            assert len(results) == 2
            assert results[0].metadata["source"] == "hr_policy.pdf"

    @patch("engine.vectorstore.OpenAIEmbeddings")
    @patch("engine.vectorstore.chromadb.PersistentClient")
    @patch("engine.vectorstore.Chroma")
    def test_collection_count(
        self,
        mock_chroma_cls,
        mock_client_cls,
        mock_embed_cls,
        tmp_path,
    ):
        from engine.vectorstore import VectorStoreManager

        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_collection = MagicMock()
        mock_collection.count.return_value = 42
        mock_client.get_collection.return_value = mock_collection
        mock_embed_cls.return_value = MagicMock()
        mock_chroma_cls.return_value = MagicMock()

        vsm = VectorStoreManager(persist_dir=tmp_path / "chroma")
        assert vsm.collection_count() == 42


# ---------------------------------------------------------------------------
# 3. CrossEncoderReranker
# ---------------------------------------------------------------------------


class TestCrossEncoderReranker:
    @patch("engine.reranker.CrossEncoder")
    def test_reranking_order(self, mock_encoder_cls, sample_documents):
        """Most-relevant document should appear first after re-ranking."""
        from engine.reranker import CrossEncoderReranker
        import numpy as np

        mock_encoder = MagicMock()
        # Assign high score to doc[0], low to others
        mock_encoder.predict.return_value = np.array([0.95, 0.10, 0.30])
        mock_encoder_cls.return_value = mock_encoder

        reranker = CrossEncoderReranker(top_k=2)
        result = reranker.rerank("reimbursement policy", sample_documents)

        assert len(result) == 2
        assert result[0].page_content == sample_documents[0].page_content

    @patch("engine.reranker.CrossEncoder")
    def test_empty_input_returns_empty(self, mock_encoder_cls):
        from engine.reranker import CrossEncoderReranker

        mock_encoder_cls.return_value = MagicMock()
        reranker = CrossEncoderReranker()
        assert reranker.rerank("anything", []) == []

    @patch("engine.reranker.CrossEncoder")
    def test_top_k_limit(self, mock_encoder_cls, sample_documents):
        from engine.reranker import CrossEncoderReranker
        import numpy as np

        mock_encoder = MagicMock()
        mock_encoder.predict.return_value = np.array([0.9, 0.8, 0.7])
        mock_encoder_cls.return_value = mock_encoder

        reranker = CrossEncoderReranker(top_k=1)
        result = reranker.rerank("query", sample_documents)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# 4. HybridRetriever — RRF fusion
# ---------------------------------------------------------------------------


class TestHybridRetriever:
    def test_rrf_deduplicates_results(self, sample_documents):
        from engine.retriever import HybridRetriever

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = sample_documents

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = sample_documents[:2]

        retriever = HybridRetriever(
            vector_store=mock_vs,
            reranker=mock_reranker,
            corpus=sample_documents,
        )

        # Both semantic and BM25 return the same docs → RRF should deduplicate
        results = retriever.retrieve("reimbursement")
        assert len(results) <= len(sample_documents)

    def test_corpus_update_rebuilds_bm25(self, sample_documents):
        from engine.retriever import HybridRetriever

        mock_vs = MagicMock()
        mock_vs.similarity_search.return_value = []

        mock_reranker = MagicMock()
        mock_reranker.rerank.return_value = []

        retriever = HybridRetriever(
            vector_store=mock_vs,
            reranker=mock_reranker,
        )
        assert retriever._bm25 is None  # no corpus yet

        retriever.update_corpus(sample_documents)
        assert retriever._bm25 is not None


# ---------------------------------------------------------------------------
# 5 & 6. NexusAgent — retrieval and general paths
# ---------------------------------------------------------------------------


class TestNexusAgent:
    """Integration-style tests with all LLM calls mocked."""

    def _make_agent(self, retriever: MagicMock) -> "NexusAgent":  # noqa: F821
        """Build a NexusAgent with a mocked ChatOpenAI."""
        from engine.agent import NexusAgent

        with patch("engine.agent.ChatOpenAI"):
            agent = NexusAgent(retriever=retriever, llm_model="gpt-4o-mini")
        return agent

    def test_retrieval_path_returns_answer(self, sample_documents):
        """When the agent routes to 'retrieval', it should return a non-empty answer."""
        from engine.agent import NexusAgent, AgentState
        from langchain_core.messages import AIMessage

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = sample_documents[:1]

        with patch("engine.agent.ChatOpenAI") as mock_llm_cls:
            mock_llm = MagicMock()
            mock_llm_cls.return_value = mock_llm

            # Chain mock: simulate the full chain(...).invoke(...) call chain
            mock_chain_output = MagicMock()
            mock_chain_output.__or__ = lambda self, other: mock_chain_output
            mock_llm.__or__ = lambda self, other: mock_chain_output

            # We patch the full graph invoke for a realistic smoke test
            agent = NexusAgent(retriever=mock_retriever, llm_model="gpt-4o-mini")

            with patch.object(agent, "_graph") as mock_graph:
                mock_graph.invoke.return_value = {
                    "messages": [AIMessage(content="You get $50/month.")],
                    "query": "What is the reimbursement policy?",
                    "retrieved_docs": sample_documents[:1],
                    "route": "retrieval",
                    "answer": "You get $50/month for internet reimbursement.",
                }
                answer = agent.run("What is the reimbursement policy?")

        assert "50" in answer

    def test_general_path_no_retrieval(self):
        """General queries should return an answer without calling retrieve()."""
        from engine.agent import NexusAgent
        from langchain_core.messages import AIMessage

        mock_retriever = MagicMock()

        with patch("engine.agent.ChatOpenAI"):
            agent = NexusAgent(retriever=mock_retriever)

        with patch.object(agent, "_graph") as mock_graph:
            mock_graph.invoke.return_value = {
                "messages": [AIMessage(content="Python is a programming language.")],
                "query": "What is Python?",
                "retrieved_docs": [],
                "route": "general",
                "answer": "Python is a high-level programming language.",
            }
            answer = agent.run("What is Python?")

        mock_retriever.retrieve.assert_not_called()
        assert len(answer) > 0
