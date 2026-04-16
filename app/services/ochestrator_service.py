"""
app/services/orchestrator_service.py
────────────────────────────────────────────────────────────────────────────
Central orchestrator: receives every query, classifies intent, then routes
to the correct downstream pipeline.

  intent == "question"         ──► existing QueryService (4-phase RAG)
  intent == "task_assignment"  ──► TaskService (persist + notify)

The orchestrator is the ONLY entry-point used by the new /orchestrate route;
the original /query route is left unchanged for backward compatibility.
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass
from typing import Any

from engine.intent_classifier import IntentClassifier, IntentResult, IntentType, TaskMeta

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Response DTOs
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class OrchestrateResponse:
    """
    Unified response envelope returned by ``POST /orchestrate``.

    One of ``rag_result`` or ``task_result`` will be populated depending
    on the detected intent; the other will be ``None``.
    """
    intent:          str               # "question" | "task_assignment"
    confidence:      float
    reasoning:       str

    # Populated when intent == "question"
    rag_result:      dict | None = None

    # Populated when intent == "task_assignment"
    task_result:     dict | None = None

    elapsed_seconds: float = 0.0


# ──────────────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────────────

class OrchestratorService:
    """
    Routes queries to the appropriate service based on detected intent.

    Parameters
    ----------
    intent_classifier:
        An :class:`engine.intent_classifier.IntentClassifier` instance.
    query_service:
        The existing ``app.services.query_service.QueryService`` instance.
    task_service:
        An :class:`app.services.task_service.TaskService` instance.
    """

    def __init__(
        self,
        intent_classifier: IntentClassifier,
        query_service:     Any,
        task_service:      Any,
    ) -> None:
        self._classifier   = intent_classifier
        self._query_svc    = query_service
        self._task_svc     = task_service

    # ------------------------------------------------------------------ public

    async def handle(
        self,
        question:      str,
        category_hint: str | None = None,
    ) -> OrchestrateResponse:
        """
        Main entry-point.

        1. Classify intent.
        2. Dispatch to RAG pipeline or task-assignment flow.
        3. Return unified :class:`OrchestrateResponse`.
        """
        t0 = time.perf_counter()

        # ── Phase 0: intent detection ─────────────────────────────────────────
        intent_result: IntentResult = await self._classifier.classify(question)
        logger.info(
            "Intent detected: %s (confidence=%.2f) | query=%r",
            intent_result.intent,
            intent_result.confidence,
            question[:120],
        )

        # ── Phase 1: route ────────────────────────────────────────────────────
        if intent_result.intent == IntentType.TASK_ASSIGNMENT:
            result = await self._handle_task_assignment(intent_result, question)
        else:
            result = await self._handle_question(question, category_hint)

        result.elapsed_seconds = round(time.perf_counter() - t0, 3)
        return result

    # ----------------------------------------------------------------- private

    async def _handle_question(
        self,
        question:      str,
        category_hint: str | None,
    ) -> OrchestrateResponse:
        """Delegate to existing 4-phase RAG QueryService."""
        rag = await self._query_svc.query(
            question=question,
            category_hint=category_hint,
        )
        # query_service returns a QueryResponse dataclass; convert to dict
        rag_dict = rag if isinstance(rag, dict) else _to_dict(rag)
        return OrchestrateResponse(
            intent="question",
            confidence=1.0,
            reasoning="Routed to RAG pipeline.",
            rag_result=rag_dict,
        )

    async def _handle_task_assignment(
        self,
        intent_result: IntentResult,
        raw_query:     str,
    ) -> OrchestrateResponse:
        """Persist the task and return confirmation."""
        meta: TaskMeta = intent_result.task_meta or TaskMeta(
            title=raw_query[:80],
            description=raw_query,
            raw_query=raw_query,
        )

        task_result = await self._task_svc.create_task(
            title=meta.title,
            description=meta.description,
            assignees=meta.assignees,
            deadline=meta.deadline,
            priority=meta.priority,
            category=meta.category,
            raw_query=raw_query,
        )

        return OrchestrateResponse(
            intent="task_assignment",
            confidence=intent_result.confidence,
            reasoning=intent_result.reasoning,
            task_result=_to_dict(task_result),
        )


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _to_dict(obj: Any) -> dict:
    """Convert a dataclass (or plain dict) to a plain dict."""
    if isinstance(obj, dict):
        return obj
    try:
        from dataclasses import asdict as _asdict
        return _asdict(obj)
    except Exception:
        return vars(obj)