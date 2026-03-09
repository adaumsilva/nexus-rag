"""
VectorStore Manager — ChromaDB-backed persistent vector index.

Responsibilities:
- Initialize and persist the ChromaDB collection.
- Embed documents using the configured embedding model.
- Expose similarity search for the hybrid retriever.
"""

import logging
from pathlib import Path
from typing import List, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from utils.text_splitter import build_splitter

logger = logging.getLogger(__name__)

_DEFAULT_PERSIST_DIR = Path("data/chroma")
_DEFAULT_COLLECTION = "nexus_knowledge"


class VectorStoreManager:
    """
    Manages the lifecycle of the ChromaDB vector store.

    Parameters
    ----------
    persist_dir : Path
        Directory where ChromaDB persists its data across restarts.
    collection_name : str
        Name of the ChromaDB collection used for document storage.
    embedding_model : str
        OpenAI embedding model identifier (e.g. ``text-embedding-3-small``).
    """

    def __init__(
        self,
        persist_dir: Path = _DEFAULT_PERSIST_DIR,
        collection_name: str = _DEFAULT_COLLECTION,
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self._persist_dir = persist_dir
        self._collection_name = collection_name

        self._embeddings = OpenAIEmbeddings(model=embedding_model)

        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        self._store: Chroma = Chroma(
            client=self._client,
            collection_name=collection_name,
            embedding_function=self._embeddings,
        )
        logger.info(
            "VectorStoreManager initialised | collection=%s persist_dir=%s",
            collection_name,
            persist_dir,
        )

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        Chunk and embed a list of LangChain Documents, then persist them.

        Parameters
        ----------
        documents : List[Document]
            Raw documents (full-page content) to be chunked and indexed.

        Returns
        -------
        List[str]
            ChromaDB-assigned IDs for the ingested chunks.
        """
        splitter = build_splitter()
        chunks = splitter.split_documents(documents)
        logger.info(
            "Indexing %d chunks derived from %d raw document(s).",
            len(chunks),
            len(documents),
        )
        ids = self._store.add_documents(chunks)
        logger.info("Successfully indexed %d chunks.", len(ids))
        return ids

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def similarity_search(
        self,
        query: str,
        k: int = 10,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """
        Return the top-k semantically similar chunks for *query*.

        Parameters
        ----------
        query : str
            The natural-language search query.
        k : int
            Number of results to retrieve before re-ranking.
        filter : Optional[dict]
            Optional ChromaDB metadata filter dict.

        Returns
        -------
        List[Document]
            Retrieved document chunks ordered by embedding similarity.
        """
        results = self._store.similarity_search(query=query, k=k, filter=filter)
        logger.debug("Semantic search returned %d results for query: %.80s", len(results), query)
        return results

    def as_retriever(self, k: int = 10):
        """Return a LangChain-compatible retriever interface."""
        return self._store.as_retriever(search_kwargs={"k": k})

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    def collection_count(self) -> int:
        """Return the total number of indexed chunks."""
        return self._client.get_collection(self._collection_name).count()
