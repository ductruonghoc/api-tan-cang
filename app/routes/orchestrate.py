"""
app/routes/orchestrate.py
────────────────────────────────────────────────────────────────────────────
FastAPI router for the unified orchestration endpoint.

Endpoints
---------
POST /orchestrate
    Accepts any natural-language query, auto-detects intent, and returns
    either a RAG answer or a task-assignment confirmation.

GET  /orchestrate/tasks
    List persisted tasks (optional filters: assignee, status).

GET  /orchestrate/tasks/{task_id}
    Retrieve a single task by ID.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/orchestrate", tags=["Orchestrate"])


# ──────────────────────────────────────────────────────────────────────────────
# Pydantic schemas
# ──────────────────────────────────────────────────────────────────────────────

class OrchestrateRequest(BaseModel):
    question:      str            = Field(..., min_length=1, description="User query or task instruction")
    category_hint: Optional[str]  = Field(None,  description="Optional RAG category hint (ignored for task assignments)")

    model_config = {"json_schema_extra": {
        "examples": [
            {
                "question": "Thủ tục đăng ký đào tạo thạc sĩ nước ngoài năm 2026 là gì?",
                "category_hint": "announcement",
            },
            {
                "question": "Giao cho anh Minh và chị Lan soạn thảo báo cáo quý II trước ngày 30/6, ưu tiên cao.",
            },
        ]
    }}


class OrchestrateResponseSchema(BaseModel):
    intent:          str
    confidence:      float
    reasoning:       str
    rag_result:      Optional[dict] = None
    task_result:     Optional[dict] = None
    elapsed_seconds: float


# ──────────────────────────────────────────────────────────────────────────────
# Dependency injection helper
# ──────────────────────────────────────────────────────────────────────────────
# The actual orchestrator instance is created in app/main.py during lifespan
# and stored in app.state.  We expose a small helper so routes stay testable.

def _get_orchestrator(request: Request):  # pragma: no cover — wired in main.py
    from fastapi import Request
    svc = getattr(request.app.state, "orchestrator_service", None)
    if svc is None:
        raise HTTPException(500, "OrchestratorService not initialised in app.state")
    return svc


def _get_task_service(request: Request):  # pragma: no cover
    svc = getattr(request.app.state, "task_service", None)
    if svc is None:
        raise HTTPException(500, "TaskService not initialised in app.state")
    return svc


# ──────────────────────────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────────────────────────

@router.post(
    "",
    response_model=OrchestrateResponseSchema,
    summary="Unified orchestration endpoint",
    description=(
        "Automatically detects whether the query is a **question** (routes to RAG pipeline) "
        "or a **task assignment** (extracts metadata and persists the task). "
        "Returns a unified response envelope."
    ),
)
async def orchestrate(
    body:    OrchestrateRequest,
    request: Request,   # FastAPI injects the Request
):
    from fastapi import Request as _R
    orchestrator = _get_orchestrator(request)
    result = await orchestrator.handle(
        question=body.question,
        category_hint=body.category_hint,
    )
    return OrchestrateResponseSchema(
        intent=result.intent,
        confidence=result.confidence,
        reasoning=result.reasoning,
        rag_result=result.rag_result,
        task_result=result.task_result,
        elapsed_seconds=result.elapsed_seconds,
    )


@router.get(
    "/tasks",
    summary="List all tasks",
    description="Returns persisted task-assignment records. Filterable by assignee and status.",
)
async def list_tasks(
    request:  Request,
    assignee: Optional[str] = Query(None, description="Filter by assignee name or email"),
    status:   Optional[str] = Query(None, description="Filter by status: pending | in_progress | done | cancelled"),
    limit:    int           = Query(50, ge=1, le=200),
):
    task_svc = _get_task_service(request)
    tasks = await task_svc.list_tasks(assignee=assignee, status=status, limit=limit)
    return {"tasks": [vars(t) if not isinstance(t, dict) else t for t in tasks], "total": len(tasks)}


@router.get(
    "/tasks/{task_id}",
    summary="Get a task by ID",
)
async def get_task(
    task_id: str,
    request: Request,
):
    task_svc = _get_task_service(request)
    task = await task_svc.get_task(task_id)
    if task is None:
        raise HTTPException(404, f"Task '{task_id}' not found.")
    return vars(task) if not isinstance(task, dict) else task