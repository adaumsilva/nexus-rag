"""
Cross-Encoder Re-Ranker

Applies a cross-encoder model to re-score and reorder candidate chunks
retrieved by the hybrid search step, maximising context relevance before
the final LLM generation call.

Model default: ``cross-encoder/ms-marco-MiniLM-L-6-v2``
(freely available on HuggingFace; no API key required).
"""

import logging
from typing import List, Tuple

from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_DEFAULT_TOP_K = 5


class CrossEncoderReranker:
    """
    Re-ranks a list of candidate documents using a cross-encoder model.

    Parameters
    ----------
    model_name : str
        HuggingFace cross-encoder model to load.
    top_k : int
        Number of documents to keep after re-ranking.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        top_k: int = _DEFAULT_TOP_K,
    ) -> None:
        self._model = CrossEncoder(model_name)
        self._top_k = top_k
        logger.info("CrossEncoderReranker loaded model=%s top_k=%d", model_name, top_k)

    def rerank(self, query: str, documents: List[Document]) -> List[Document]:
        """
        Score every (query, document) pair and return the top-k results.

        Parameters
        ----------
        query : str
            The original user query.
        documents : List[Document]
            Candidate chunks to re-rank.

        Returns
        -------
        List[Document]
            Re-ranked subset, highest relevance first.
        """
        if not documents:
            return []

        pairs: List[Tuple[str, str]] = [
            (query, doc.page_content) for doc in documents
        ]
        scores: List[float] = self._model.predict(pairs).tolist()

        scored = sorted(
            zip(scores, documents),
            key=lambda x: x[0],
            reverse=True,
        )

        top_docs = [doc for _, doc in scored[: self._top_k]]
        logger.debug(
            "Re-ranking: %d candidates → %d selected | top_score=%.4f",
            len(documents),
            len(top_docs),
            scored[0][0] if scored else 0.0,
        )
        return top_docs
