"""
app/routes/query.py
FastAPI router for the query endpoint.

POST /query   – Accept a question, run the full RAG pipeline, return answer + citations.
GET  /query/history – (optional) retrieve recent queries from SQLite (future).
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.services.query_service import (
    QueryResult,
    answer_query,
    get_conversation_history,
)
from core.database import get_session, User
from core.logging_config import logger
from app.services.auth.dependencies import get_current_user

router = APIRouter(prefix="/query", tags=["query"])


# ── Schemas ───────────────────────────────────────────────────────────────────


class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        max_length=4000,
        description="The question to answer using ingested documents",
        examples=["Thủ tục báo mất tài sản như thế nào?"],
    )
    user_id: Optional[str] = Field(
        default="default",
        max_length=100,
        description="Logical user identifier",
    )
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Conversation id for multi-turn history",
    )
    # category_hint: Optional[str] = Field(
    #     default=None,
    #     description=(
    #         "Optional category to restrict retrieval "
    #         "(e.g. 'legal', 'contract', 'announcement')"
    #     ),
    # )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=20,
        description="Override default FAISS top-K for this request",
    )


class SourceOut(BaseModel):
    source_index: int
    chunk_id: int
    parent_chunk_id: Optional[int]
    media_file_id: int
    original_name: str
    page_number: Optional[int]
    score: float
    content_preview: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    conversation_id: Optional[str] = None
    sources: list[SourceOut]
    from_cache: bool
    category: Optional[str]
    hyde_query: Optional[str] = Field(
        None,
        description="The HyDE-expanded query used for retrieval (if applicable)",
    )
    elapsed_seconds: float
    phase_timings: dict[str, float]
    thinking: Optional[str] = Field(
        None,
        description="The LLM's thinking process before generating the answer (if present)",
    )


class HistoryMessageOut(BaseModel):
    id: int
    role: str
    content: str
    turn_index: int
    created_at: datetime


class HistoryResponse(BaseModel):
    conversation_id: str
    count: int
    messages: list[HistoryMessageOut]


# ── Endpoint ──────────────────────────────────────────────────────────────────


@router.post(
    "",
    response_model=QueryResponse,
    summary="Ask a question and get an answer with source citations",
)
async def query_endpoint(
    body: QueryRequest,
    session: AsyncSession = Depends(get_session),
    current_user: User = Depends(get_current_user),
) -> QueryResponse:
    """
    Full RAG query pipeline:

    1. Check Redis semantic cache (>0.90 similarity → instant return).
    2. Route query intent via Gemini Flash → category + optional HyDE expansion.
    3. FAISS child search → SQLite parent JOIN → context block.
    4. Generate answer with Llama/Gemini, store in cache.

    Returns the answer text plus numbered `[Nguồn N]` citations with metadata.
    """
    logger.info("POST /query user={} question={!r}", current_user.phone, body.question[:80])

    try:
        result: QueryResult = await answer_query(
            session=session,
            question=body.question,
            user_id=current_user.phone,  # Use phone as identifier
            conversation_id=body.conversation_id,
        )
    except Exception as e:
        logger.exception("Query pipeline error: {}", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {e}",
        )

    return QueryResponse(
        question=result.question,
        answer=result.answer,
        conversation_id=result.conversation_id,
        sources=[
            SourceOut(
                source_index=src.source_index,
                chunk_id=src.chunk_id,
                parent_chunk_id=src.parent_chunk_id,
                media_file_id=src.media_file_id,
                original_name=src.original_name,
                page_number=src.page_number,
                score=src.score,
                content_preview=src.content_preview,
            )
            for src in result.sources
        ],
        from_cache=result.from_cache,
        category=result.category,
        hyde_query=result.hyde_query,
        thinking=result.thinking,  # ← NEW
        elapsed_seconds=result.elapsed_seconds,
        phase_timings=result.phase_timings,
    )


@router.get(
    "/history/{conversation_id}",
    response_model=HistoryResponse,
    summary="Get chat history for one conversation",
)
async def query_history_endpoint(
    conversation_id: str,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
) -> HistoryResponse:
    if limit < 1 or limit > 200:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="limit must be between 1 and 200",
        )

    messages = await get_conversation_history(
        session=session,
        conversation_id=conversation_id,
        limit=limit,
    )

    return HistoryResponse(
        conversation_id=conversation_id,
        count=len(messages),
        messages=[HistoryMessageOut(**m) for m in messages],
    )
