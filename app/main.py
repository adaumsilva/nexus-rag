"""
NexusRAG — FastAPI Application Entry Point

Startup sequence
----------------
1. Load environment variables.
2. Initialise VectorStoreManager (ChromaDB).
3. Initialise CrossEncoderReranker (local HuggingFace model).
4. Initialise HybridRetriever (semantic + BM25 + re-rank).
5. Initialise NexusAgent (LangGraph pipeline).
6. Register API routers.
"""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import query_router, upload_router
from engine.agent import NexusAgent
from engine.reranker import CrossEncoderReranker
from engine.retriever import HybridRetriever
from engine.vectorstore import VectorStoreManager

# ---------------------------------------------------------------------------
# Logging configuration
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

load_dotenv()  # reads .env in the working directory

_OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
_LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
_EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
_RERANKER_MODEL = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
_CHROMA_PERSIST_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", "data/chroma"))

# ---------------------------------------------------------------------------
# Lifespan (startup / shutdown)
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Initialise and teardown all stateful components."""
    logger.info("=== NexusRAG startup ===")

    if not _OPENAI_API_KEY:
        logger.warning(
            "OPENAI_API_KEY is not set. Set it in .env before making queries."
        )

    # 1. Vector store
    vector_store = VectorStoreManager(
        persist_dir=_CHROMA_PERSIST_DIR,
        embedding_model=_EMBED_MODEL,
    )

    # 2. Re-ranker
    reranker = CrossEncoderReranker(model_name=_RERANKER_MODEL)

    # 3. Retriever
    retriever = HybridRetriever(
        vector_store=vector_store,
        reranker=reranker,
    )

    # 4. Agent
    agent = NexusAgent(retriever=retriever, llm_model=_LLM_MODEL)

    # Attach to app.state so routes can access via dependency injection
    application.state.vector_store = vector_store
    application.state.retriever = retriever
    application.state.agent = agent

    logger.info("=== NexusRAG ready — all components initialised ===")
    yield

    logger.info("=== NexusRAG shutdown ===")


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="NexusRAG: Enterprise Knowledge Agent",
    description=(
        "A production-grade Retrieval-Augmented Generation system for corporate "
        "document intelligence. Powered by LangChain, LangGraph, ChromaDB, and OpenAI."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS — tighten in production to your actual frontend origin(s)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

app.include_router(query_router, prefix="/api/v1")
app.include_router(upload_router, prefix="/api/v1")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@app.get("/health", tags=["System"], summary="Health check")
async def health_check() -> dict:
    """Returns service liveness status and indexed document count."""
    vs: VectorStoreManager | None = getattr(app.state, "vector_store", None)
    try:
        count = vs.collection_count() if vs else -1
    except Exception:
        count = -1

    return {
        "status": "ok",
        "service": "NexusRAG",
        "indexed_chunks": count,
    }
