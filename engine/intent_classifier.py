"""
engine/intent_classifier.py
────────────────────────────────────────────────────────────────────────────
Classifies an incoming query into one of two intents:

  • "question"         — user wants a RAG-based answer
  • "task_assignment"  — user wants to assign a task to one or more other users

When the intent is task_assignment the classifier also extracts structured
metadata (assignees, title, description, deadline, priority) so the
orchestrator can immediately act on it without a second LLM round-trip.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Domain model
# ──────────────────────────────────────────────────────────────────────────────

class IntentType(str, Enum):
    QUESTION        = "question"
    TASK_ASSIGNMENT = "task_assignment"


@dataclass
class TaskMeta:
    """Structured metadata extracted when intent == TASK_ASSIGNMENT."""
    title:       str
    description: str
    assignees:   list[str]           = field(default_factory=list)
    deadline:    str | None          = None   # ISO-8601 date string if detected
    priority:    str                 = "normal"   # low / normal / high / urgent
    category:    str | None          = None   # mirrors RAG category hint if relevant
    raw_query:   str                 = ""


@dataclass
class IntentResult:
    intent:    IntentType
    task_meta: TaskMeta | None = None
    confidence: float          = 1.0
    reasoning:  str            = ""


# ──────────────────────────────────────────────────────────────────────────────
# Prompt
# ──────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """
Bạn là một bộ phân loại ý định (intent classifier) cho hệ thống eOffice.
Nhiệm vụ: phân tích nội dung người dùng nhập vào và xác định đây là:

1. "question"  – người dùng đang hỏi để lấy thông tin / tra cứu tài liệu.
2. "task_assignment" – người dùng đang giao việc / yêu cầu một hoặc nhiều
   người khác thực hiện một nhiệm vụ cụ thể.

Trả về JSON THUẦN TÚY (không có markdown, không có backtick), tuân theo
ĐÚNG schema sau:

{
  "intent": "question" | "task_assignment",
  "confidence": <0.0 – 1.0>,
  "reasoning": "<giải thích ngắn gọn bằng tiếng Việt>",
  "task_meta": {                          // chỉ có khi intent = task_assignment
    "title": "<tiêu đề ngắn gọn của công việc>",
    "description": "<mô tả đầy đủ>",
    "assignees": ["<tên hoặc email>", ...],
    "deadline": "<ISO date hoặc chuỗi mô tả, null nếu không có>",
    "priority": "low" | "normal" | "high" | "urgent",
    "category": "<danh mục liên quan hoặc null>"
  }
}

Ví dụ nhận dạng task_assignment:
- "Giao cho anh Minh soạn thảo báo cáo quý II trước ngày 30/6"
- "Nhờ phòng IT kiểm tra lại hệ thống email server, ưu tiên cao"
- "Yêu cầu chị Lan và anh Hùng phối hợp hoàn thiện hợp đồng số 123"
- "Assign task cho team kế toán: đối soát công nợ tháng 5 trước thứ Sáu"

Ví dụ nhận dạng question:
- "Thủ tục đăng ký đào tạo thạc sĩ nước ngoài là gì?"
- "Quy định nghỉ phép năm 2025 như thế nào?"
- "Tìm văn bản về chính sách lương tháng 13"
""".strip()


# ──────────────────────────────────────────────────────────────────────────────
# Classifier
# ──────────────────────────────────────────────────────────────────────────────

class IntentClassifier:
    """
    Uses the configured LLM client to classify query intent.

    Falls back to a simple heuristic when the LLM call fails so the
    orchestrator is never blocked.
    """

    # Vietnamese + English keywords that strongly indicate task assignment
    _TASK_KEYWORDS: list[str] = [
        r"\bgiao\s+(cho|việc)\b",
        r"\byêu\s+cầu\b.*\bthực\s+hiện\b",
        r"\bnhờ\b.*\bhoàn\s+thiện\b",
        r"\bassign\b",
        r"\bphân\s+công\b",
        r"\bđề\s+nghị\b.*\bphối\s+hợp\b",
        r"\byêu\s+cầu\b.*\bkiểm\s+tra\b",
        r"\bchỉ\s+đạo\b",
        r"\btriển\s+khai\b.*\bngay\b",
    ]
    _TASK_RE = re.compile("|".join(_TASK_KEYWORDS), re.IGNORECASE | re.UNICODE)

    def __init__(self, llm_client: Any) -> None:
        """
        Parameters
        ----------
        llm_client:
            An instance of ``engine.llm_client.LLMClient`` (or any object
            with an async ``generate(system, user) -> str`` method).
        """
        self._llm = llm_client

    # ------------------------------------------------------------------ public

    async def classify(self, query: str) -> IntentResult:
        """
        Classify *query* and return an :class:`IntentResult`.

        Never raises — falls back to Heuristic Classification on any exception.
        """
        try:
            intent_result = await self._llm_classify(query)
            task_meta = intent_result.task_meta
            if (
                intent_result.intent == IntentType.TASK_ASSIGNMENT
                and (
                    task_meta is None
                    or task_meta.title == ""
                    or task_meta.assignees == []
                )
            ):
                # Heuristic is too weak to extract metadata, so call LLM for richer task fields.
                return self._heuristic_classify(query)

            return intent_result
            
        except Exception as exc:
            logger.warning("LLM intent classification failed (%s); falling back to Heuristic Classification.", exc)
            return self._heuristic_classify(query)

    # ----------------------------------------------------------------- private

    async def _llm_classify(self, query: str) -> IntentResult:
        raw = await self._llm.chat(
            system_prompt=_SYSTEM_PROMPT,
            user_prompt=query,
        )
        # 1. Strip the <think>...</think> block and its content
        # flags=re.DOTALL ensures it catches tags spanning multiple lines
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)

        # 2. Strip accidental markdown fences (your existing logic)
        raw = re.sub(r"```[a-z]*", "", raw).strip().strip("`").strip()

        # 3. Parse the cleaned JSON
        data: dict = json.loads(raw)
        intent_str: str = data.get("intent", "question")
        intent = IntentType(intent_str)

        task_meta: TaskMeta | None = None
        if intent == IntentType.TASK_ASSIGNMENT and "task_meta" in data:
            tm = data["task_meta"]
            task_meta = TaskMeta(
                title=tm.get("title", ""),
                description=tm.get("description", query),
                assignees=tm.get("assignees") or [],
                deadline=tm.get("deadline"),
                priority=tm.get("priority", "normal"),
                category=tm.get("category"),
                raw_query=query,
            )

        return IntentResult(
            intent=intent,
            task_meta=task_meta,
            confidence=float(data.get("confidence", 0.9)),
            reasoning=data.get("reasoning", ""),
        )

    def _heuristic_classify(self, query: str) -> IntentResult:
        """Lightweight regex fallback — no LLM required."""
        if self._TASK_RE.search(query):
            return IntentResult(
                intent=IntentType.TASK_ASSIGNMENT,
                task_meta=TaskMeta(
                    title=query[:80],
                    description=query,
                    raw_query=query,
                ),
                confidence=0.65,
                reasoning="Heuristic: task-assignment keywords detected.",
            )
        return IntentResult(
            intent=IntentType.QUESTION,
            confidence=0.75,
            reasoning="Heuristic: no task-assignment keywords found.",
        )