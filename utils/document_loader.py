"""
Document Loaders

Thin wrappers around LangChain community loaders that:
- Attach a ``source`` metadata key so citations work downstream.
- Return consistently-typed ``List[Document]`` objects.

Supported formats
-----------------
- PDF  (via ``PyPDFLoader``)
- Markdown / plain text  (via ``UnstructuredMarkdownLoader``)
"""

import logging
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, UnstructuredMarkdownLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


def load_pdf(path: Path, source_name: str | None = None) -> List[Document]:
    """
    Load a PDF file and return one Document per page.

    Parameters
    ----------
    path : Path
        Filesystem path to the PDF file.
    source_name : str, optional
        Human-readable name stored in ``document.metadata["source"]``.
        Defaults to the file's stem.

    Returns
    -------
    List[Document]
        One LangChain Document per page, with enriched metadata.
    """
    source = source_name or path.stem
    logger.info("Loading PDF: %s | source_name=%s", path, source)

    loader = PyPDFLoader(str(path))
    documents = loader.load()

    for doc in documents:
        doc.metadata.setdefault("source", source)
        doc.metadata.setdefault("file_type", "pdf")

    logger.info("Loaded %d page(s) from '%s'.", len(documents), source)
    return documents


def load_markdown(path: Path, source_name: str | None = None) -> List[Document]:
    """
    Load a Markdown (or plain text) file as a single Document.

    Parameters
    ----------
    path : Path
        Filesystem path to the Markdown / text file.
    source_name : str, optional
        Human-readable name stored in ``document.metadata["source"]``.

    Returns
    -------
    List[Document]
        Typically a single Document containing the full file content.
    """
    source = source_name or path.stem
    logger.info("Loading Markdown: %s | source_name=%s", path, source)

    loader = UnstructuredMarkdownLoader(str(path), mode="single")
    documents = loader.load()

    for doc in documents:
        doc.metadata["source"] = source
        doc.metadata["file_type"] = "markdown"

    logger.info("Loaded %d section(s) from '%s'.", len(documents), source)
    return documents
