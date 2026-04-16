"""
app/services/task_service.py
────────────────────────────────────────────────────────────────────────────
Handles the full lifecycle of a task that was detected by the orchestrator:
 
  1. Persist the task to SQLite  (``tasks`` table)
  2. Return a structured ``TaskResult`` with the saved task ID
 
The SQLAlchemy model is defined inline so this module is self-contained;
the ``tasks`` table is created automatically via ``Base.metadata.create_all``
inside ``core/database.py`` (just import ``Task`` there).
"""
 
from __future__ import annotations
 
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
 
from sqlalchemy import (
    select,
)
 
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Result DTOs
# ──────────────────────────────────────────────────────────────────────────────
 
@dataclass
class TaskResult:
    task_id:     str
    title:       str
    description: str
    assignees:   list[str]
    deadline:    str | None
    priority:    str
    category:    str | None
    created_at:  str          # ISO-8601
    status:      str          # always "pending" on creation

class TaskService:
    """
    Persists and retrieves tasks from SQLite via an async SQLAlchemy session.
 
    Parameters
    ----------
    session_factory:
        An ``async_sessionmaker`` (or any callable that returns an
        ``AsyncSession`` context manager).
    task_model:
        The ORM class returned by :func:`_build_model`.
    """
 
    def __init__(self, session_factory: Any, task_model: Any) -> None:
        self._sf    = session_factory
        self._model = task_model
 
    # ------------------------------------------------------------------ public
 
    async def create_task(
        self,
        *,
        title:       str,
        description: str,
        assignees:   list[str],
        deadline:    str | None = None,
        priority:    str        = "normal",
        category:    str | None = None,
        raw_query:   str        = "",
    ) -> TaskResult:
        """Persist a new task and return its result DTO."""
        task_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
 
        async with self._sf() as session:
            obj = self._model(
                id=task_id,
                title=title,
                description=description,
                assignees=assignees,
                deadline=deadline,
                priority=priority,
                category=category,
                raw_query=raw_query,
                status="pending",
                created_at=now,
                updated_at=now,
            )
            session.add(obj)
            await session.commit()
            logger.info("Task created: id=%s title=%r assignees=%s", task_id, title, assignees)
 
        return TaskResult(
            task_id=task_id,
            title=title,
            description=description,
            assignees=assignees,
            deadline=deadline,
            priority=priority,
            category=category,
            created_at=now.isoformat(),
            status="pending",
        )
 
    async def get_task(self, task_id: str) -> TaskResult | None:
        """Fetch a task by ID; returns None if not found."""
        async with self._sf() as session:
            obj = await session.get(self._model, task_id)
            if obj is None:
                return None
            return self._to_result(obj)
 
    async def list_tasks(
        self,
        *,
        assignee: str | None = None,
        status:   str | None = None,
        limit:    int        = 50,
    ) -> list[TaskResult]:
        """List tasks with optional filters."""
        async with self._sf() as session:
            stmt = select(self._model).order_by(self._model.created_at.desc()).limit(limit)
            if assignee:
                # JSON array contains check — works for SQLite JSON1
                stmt = stmt.where(self._model.assignees.contains(assignee))
            if status:
                stmt = stmt.where(self._model.status == status)
            rows = (await session.execute(stmt)).scalars().all()
            return [self._to_result(r) for r in rows]
 
    # ----------------------------------------------------------------- private
 
    @staticmethod
    def _to_result(obj: Any) -> TaskResult:
        return TaskResult(
            task_id=obj.id,
            title=obj.title,
            description=obj.description,
            assignees=obj.assignees or [],
            deadline=obj.deadline,
            priority=obj.priority,
            category=obj.category,
            created_at=obj.created_at.isoformat(),
            status=obj.status,
        )