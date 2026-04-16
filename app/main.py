"""
app/main.py
FastAPI application factory and lifespan manager.

Startup sequence
----------------
1. Setup logging (Loguru)
2. Ensure directories exist
3. Initialise SQLite (create tables if needed)
4. Pre-load embedding model (warm-up inference)
5. Load/create FAISS index
6. Connect Redis cache (optional, non-fatal)
7. Register routers

Shutdown sequence
-----------------
1. Flush FAISS index to disk
2. Close Redis connection
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.services.query_service import answer_query
from app.services.task_service import TaskService
from app.services.ochestrator_service import OrchestratorService

from engine.intent_classifier import IntentClassifier
from engine.llm_client import get_llm_generator

from core import database as db
from core.config import get_settings
from core.database import init_db, Task
from core.logging_config import logger, setup_logging

class QueryServiceAdapter:
    async def query(self, question: str, category_hint: str | None = None):
        async with db._async_session_factory() as session:
            return await answer_query(session=session, question=question)

# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── STARTUP ───────────────────────────────────────────────────────────────
    s = get_settings()
    setup_logging(log_level=s.LOG_LEVEL, log_dir=Path("./logs"))

    logger.info("=" * 60)
    logger.info("Starting {} v{}", s.APP_NAME, s.APP_VERSION)
    logger.info("=" * 60)
    logger.info("LLM provider : {}", s.LLM_PROVIDER)
    logger.info("Embedding    : {}", s.EMBEDDING_MODEL)
    logger.info("FAISS index  : {}", s.FAISS_INDEX_PATH)
    logger.info("SQLite DB    : {}", s.DB_PATH)

    # Initialise database (creates tables)
    logger.info("Initialising database …")
    init_db(db_path=s.sqlite_url, sync_url=s.sqlite_sync_url)
    logger.info("Database ready.")

    if db._async_session_factory is None:
        raise RuntimeError("DB session factory not initialized")

    task_service = TaskService(session_factory=db._async_session_factory, task_model=Task)
    orchestrator = OrchestratorService(
        intent_classifier=IntentClassifier(llm_client=get_llm_generator()),
        query_service=QueryServiceAdapter(),
        task_service=task_service,
    )

    app.state.task_service = task_service
    app.state.orchestrator_service = orchestrator

    # Pre-load embedding model
    logger.info("Loading embedding model …")
    from engine.embedder import get_embedder
    get_embedder()    # triggers download + warm-up

    # Load FAISS index
    logger.info("Loading FAISS index …")
    from engine.faiss_store import get_faiss_store
    store = get_faiss_store()
    logger.info("FAISS index loaded ({} vectors).", store.total_vectors)

    # Connect Redis cache (non-fatal)
    from engine.cache import get_cache
    await get_cache().connect()

    logger.info("Startup complete. Ready to serve requests.")
    logger.info("Docs: http://localhost:8000/docs")

    yield   # ← application is running

    # ── SHUTDOWN ──────────────────────────────────────────────────────────────
    logger.info("Shutting down …")

    store.save()
    logger.info("FAISS index saved.")

    await get_cache().close()
    logger.info("Goodbye.")


# ── App factory ───────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    s = get_settings()

    app = FastAPI(
        title=s.APP_NAME,
        version=s.APP_VERSION,
        description=(
            "Vietnamese-focused RAG API for EOffice documents.\n\n"
            "**Pipeline**: Document ingestion → Vietnamese embeddings → "
            "FAISS retrieval → Gemini generation.\n\n"
            "**Key endpoints**:\n"
            "- `POST /ingest/directory` – Batch ingest a folder of documents.\n"
            "- `POST /ingest/upload` – Upload and ingest a single file.\n"
            "- `POST /query` – Ask a question, get an answer with citations.\n"
            "- `GET /health/stats` – Index statistics."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # ── CORS ──────────────────────────────────────────────────────────────────
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if s.DEBUG else ["http://localhost:3000", "https://tcsg-chatbot-main.vercel.app"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request logging middleware ─────────────────────────────────────────────
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        import time
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            "{} {} → {} ({:.1f}ms)",
            request.method,
            request.url.path,
            response.status_code,
            elapsed,
        )
        return response

    # ── Global exception handler ──────────────────────────────────────────────
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled exception on {} {}: {}", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "error": str(exc)},
        )

    # ── Routes ────────────────────────────────────────────────────────────────
    from app.routes.health import router as health_router
    from app.routes.ingest import router as ingest_router
    from app.routes.query import router as query_router
    from app.routes.sync import router as sync_router
<<<<<<< HEAD
    from app.routes.orchestrate import router as orchestrate_router
=======
    from app.routes.auth import router as auth_router
>>>>>>> origin/feature/auth

    app.include_router(health_router)
    app.include_router(ingest_router)
    app.include_router(query_router)
    app.include_router(sync_router)
<<<<<<< HEAD
    app.include_router(orchestrate_router)
=======
    app.include_router(auth_router)
>>>>>>> origin/feature/auth

    # Root redirect
    @app.get("/", include_in_schema=False)
    async def root():
        return {"message": f"{s.APP_NAME} is running. Visit /docs for the API."}

    return app


# ── Entry point ───────────────────────────────────────────────────────────────

app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=get_settings().DEBUG,
        log_level=get_settings().LOG_LEVEL.lower(),
    )
