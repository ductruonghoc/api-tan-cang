"""
app/routes/health.py
Health check and system stats endpoints.

GET /health       – Liveness probe (always 200 if server is up)
GET /health/ready – Readiness probe (checks DB + FAISS are loaded)
GET /health/stats – Index statistics (document count, vector count, etc.)
"""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import get_settings
from core.database import FaissIndex, MediaChunk, MediaFile, get_session
from core.logging_config import logger
from engine.embedder import get_embedder
from engine.faiss_store import get_faiss_store

router = APIRouter(prefix="/health", tags=["health"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class HealthOut(BaseModel):
    status: str
    timestamp: str
    version: str


class ReadinessOut(BaseModel):
    status: str
    db: str
    faiss: str
    embedding_model: str
    total_vectors: int


class StatsOut(BaseModel):
    total_documents: int
    total_parent_chunks: int
    total_child_chunks: int
    total_vectors_faiss: int
    embedding_model: str
    embedding_dim: int
    llm_provider: str
    redis_enabled: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.get("", response_model=HealthOut, summary="Liveness probe")
async def health_check() -> HealthOut:
    s = get_settings()
    return HealthOut(
        status="ok",
        timestamp=datetime.utcnow().isoformat() + "Z",
        version=s.APP_VERSION,
    )


@router.get("/ready", response_model=ReadinessOut, summary="Readiness probe")
async def readiness(session: AsyncSession = Depends(get_session)) -> ReadinessOut:
    db_status = "error"
    faiss_total = 0

    try:
        await session.execute(text("SELECT 1"))
        db_status = "ok"
    except Exception as e:
        logger.error("DB readiness check failed: {}", e)

    try:
        store = get_faiss_store()
        faiss_total = store.total_vectors
        faiss_status = "ok"
    except Exception as e:
        logger.error("FAISS readiness check failed: {}", e)
        faiss_status = f"error: {e}"

    s = get_settings()
    embedder = get_embedder()

    return ReadinessOut(
        status="ok" if db_status == "ok" else "degraded",
        db=db_status,
        faiss=faiss_status,
        embedding_model=embedder.model_name,
        total_vectors=faiss_total,
    )


@router.get("/stats", response_model=StatsOut, summary="Index and model statistics")
async def stats(session: AsyncSession = Depends(get_session)) -> StatsOut:
    s = get_settings()

    # Document count
    r = await session.execute(select(func.count()).select_from(MediaFile))
    total_docs = r.scalar_one()

    # Parent chunks (parent_id IS NULL)
    r = await session.execute(
        select(func.count()).select_from(MediaChunk).where(MediaChunk.parent_id.is_(None))
    )
    total_parents = r.scalar_one()

    # Child chunks
    r = await session.execute(
        select(func.count()).select_from(MediaChunk).where(MediaChunk.parent_id.isnot(None))
    )
    total_children = r.scalar_one()

    store = get_faiss_store()
    embedder = get_embedder()

    return StatsOut(
        total_documents=total_docs,
        total_parent_chunks=total_parents,
        total_child_chunks=total_children,
        total_vectors_faiss=store.total_vectors,
        embedding_model=embedder.model_name,
        embedding_dim=embedder.dim,
        llm_provider=s.LLM_PROVIDER,
        redis_enabled=s.REDIS_ENABLED,
    )
