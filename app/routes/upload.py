"""
/upload — Document ingestion endpoint.

Accepts PDF or Markdown files, loads them into LangChain Documents,
and indexes the resulting chunks into the vector store + BM25 corpus.
"""

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from app.schemas.upload import UploadResponse
from engine.retriever import HybridRetriever
from engine.vectorstore import VectorStoreManager
from utils.document_loader import load_pdf, load_markdown

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/upload", tags=["Ingestion"])

_SUPPORTED_TYPES = {
    "application/pdf": "pdf",
    "text/markdown": "markdown",
    "text/plain": "markdown",  # treat plain text as markdown
}


def _get_vector_store() -> VectorStoreManager:
    from app.main import app

    vs: VectorStoreManager | None = getattr(app.state, "vector_store", None)
    if vs is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store not initialised.",
        )
    return vs


def _get_retriever() -> HybridRetriever:
    from app.main import app

    retriever: HybridRetriever | None = getattr(app.state, "retriever", None)
    if retriever is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retriever not initialised.",
        )
    return retriever


@router.post(
    "/",
    response_model=UploadResponse,
    summary="Ingest a document into the knowledge base",
    description=(
        "Upload a PDF or Markdown file. The document is chunked, embedded, "
        "and persisted in the vector store. The BM25 index is also updated."
    ),
)
async def upload_endpoint(
    file: UploadFile,
    vector_store: VectorStoreManager = Depends(_get_vector_store),
    retriever: HybridRetriever = Depends(_get_retriever),
) -> UploadResponse:
    """
    Ingest a document into the NexusRAG knowledge base.

    - **file**: PDF (``.pdf``) or Markdown (``.md`` / ``.txt``) file.
    """
    content_type = file.content_type or ""
    filename = file.filename or "unknown"

    # Determine loader by MIME type or file extension
    doc_type = _SUPPORTED_TYPES.get(content_type)
    if doc_type is None:
        ext = Path(filename).suffix.lower()
        doc_type = "pdf" if ext == ".pdf" else "markdown" if ext in {".md", ".txt"} else None

    if doc_type is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{content_type}'. Upload PDF or Markdown.",
        )

    logger.info("POST /upload | filename=%s content_type=%s", filename, content_type)

    # Write upload to a temp file so file-based loaders can access it
    try:
        raw_bytes = await file.read()
        suffix = ".pdf" if doc_type == "pdf" else ".md"

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        # Load documents
        if doc_type == "pdf":
            documents = load_pdf(tmp_path, source_name=filename)
        else:
            documents = load_markdown(tmp_path, source_name=filename)

        if not documents:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="No content could be extracted from the uploaded file.",
            )

        # Index into vector store
        chunk_ids = vector_store.add_documents(documents)

        # Update BM25 corpus
        retriever.update_corpus(documents)

        logger.info(
            "Ingestion complete | filename=%s chunks=%d",
            filename,
            len(chunk_ids),
        )
        return UploadResponse(filename=filename, chunks_indexed=len(chunk_ids))

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Upload failed for %s: %s", filename, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Document ingestion failed. See server logs for details.",
        ) from exc
    finally:
        if "tmp_path" in locals() and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
