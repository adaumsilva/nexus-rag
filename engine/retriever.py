"""
Hybrid Retriever — Semantic + BM25 Keyword Fusion

Combines dense vector similarity search (ChromaDB) with sparse BM25
keyword retrieval (rank_bm25). The two result sets are merged using
Reciprocal Rank Fusion (RRF) before being handed to the cross-encoder
re-ranker.

RRF formula:  score(d) = Σ  1 / (k + rank_i(d))   for each ranker i
"""

import logging
from typing import List

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from engine.reranker import CrossEncoderReranker
from engine.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)

_RRF_K = 60  # constant that controls RRF score spread


class HybridRetriever:
    """
    Fuses semantic and keyword retrieval via Reciprocal Rank Fusion (RRF),
    then applies cross-encoder re-ranking to the merged candidate set.

    Parameters
    ----------
    vector_store : VectorStoreManager
        Initialised vector store for semantic search.
    reranker : CrossEncoderReranker
        Cross-encoder used for final re-ranking.
    semantic_k : int
        Number of candidates to pull from the vector store.
    bm25_k : int
        Number of candidates to pull from BM25.
    corpus : List[Document]
        Full in-memory corpus fed to the BM25 index (refreshed on upload).
    """

    def __init__(
        self,
        vector_store: VectorStoreManager,
        reranker: CrossEncoderReranker,
        semantic_k: int = 10,
        bm25_k: int = 10,
        corpus: List[Document] | None = None,
    ) -> None:
        self._vector_store = vector_store
        self._reranker = reranker
        self._semantic_k = semantic_k
        self._bm25_k = bm25_k
        self._corpus: List[Document] = corpus or []
        self._bm25: BM25Retriever | None = self._build_bm25()

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def retrieve(self, query: str) -> List[Document]:
        """
        Execute hybrid retrieval for *query* and return re-ranked results.

        Steps
        -----
        1. Semantic search via ChromaDB.
        2. BM25 keyword search (if corpus is available).
        3. RRF score fusion.
        4. Cross-encoder re-ranking.

        Parameters
        ----------
        query : str
            User's natural-language query.

        Returns
        -------
        List[Document]
            Top-k most relevant chunks after re-ranking.
        """
        # 1. Semantic candidates
        semantic_docs = self._vector_store.similarity_search(query, k=self._semantic_k)
        logger.debug("Semantic retrieval: %d docs", len(semantic_docs))

        # 2. BM25 candidates
        bm25_docs: List[Document] = []
        if self._bm25 is not None:
            bm25_docs = self._bm25.get_relevant_documents(query)
            logger.debug("BM25 retrieval: %d docs", len(bm25_docs))

        # 3. RRF fusion
        fused = self._reciprocal_rank_fusion(semantic_docs, bm25_docs)
        logger.info("Hybrid fusion produced %d unique candidates.", len(fused))

        # 4. Re-rank
        reranked = self._reranker.rerank(query, fused)
        logger.info("Final reranked result set: %d documents.", len(reranked))
        return reranked

    def update_corpus(self, new_documents: List[Document]) -> None:
        """
        Add documents to the BM25 corpus and rebuild the index.

        Call this after every successful document ingestion so the
        keyword index stays in sync with the vector store.
        """
        self._corpus.extend(new_documents)
        self._bm25 = self._build_bm25()
        logger.info("BM25 corpus updated | total_docs=%d", len(self._corpus))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_bm25(self) -> BM25Retriever | None:
        if not self._corpus:
            return None
        retriever = BM25Retriever.from_documents(self._corpus)
        retriever.k = self._bm25_k
        return retriever

    @staticmethod
    def _reciprocal_rank_fusion(
        *ranked_lists: List[Document],
        k: int = _RRF_K,
    ) -> List[Document]:
        """Merge multiple ranked document lists via RRF."""
        scores: dict[str, float] = {}
        doc_map: dict[str, Document] = {}

        for ranked in ranked_lists:
            for rank, doc in enumerate(ranked, start=1):
                # Use page_content hash as a stable deduplication key.
                key = str(hash(doc.page_content))
                scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
                doc_map[key] = doc

        sorted_keys = sorted(scores, key=lambda k_: scores[k_], reverse=True)
        return [doc_map[k] for k in sorted_keys]
