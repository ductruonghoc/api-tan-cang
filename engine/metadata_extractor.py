"""
engine/metadata_extractor.py
Extracts 5W structured metadata from a user query or document text
using a fast LLM call (router model).

Framework: What, Which, Who, Why, When — all as noun phrases for keyword search.

The 5 fields map to filter columns on MediaFile:
  what  → MediaFile.meta_what   (main entity/event: 5-10 words, ~150 chars)
  which → MediaFile.meta_which  (category/classification: 3-7 words, ~100 chars)
  who   → MediaFile.meta_who    (stakeholder/person: 3-5 words, ~80 chars)
  why   → MediaFile.meta_why    (purpose/goal: 10-15 words, ~150 chars)
  when  → MediaFile.meta_when   (timeframe: 3-5 words, ~80 chars, e.g. "Tháng 01/2026")

Usage
-----
  meta = await extract_query_metadata(question)   # from a user query
  meta = await extract_doc_metadata(full_text)    # from a document during ingest
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from core.logging_config import logger
from engine.llm_client import get_llm_router, safe_parse_json


# ─────────────────────────────────────────────────────────────────────────────
# Dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FileMetadata:
    """
    Structured 5W metadata extracted from a query or document.
    All fields are Optional – None means "no filter / unknown".
    Each field is a noun phrase optimized for keyword search.
    """
    what:  Optional[str] = None   # main entity/event (5-10 words, ~150 chars)
    which: Optional[str] = None   # category/classification (3-7 words, ~100 chars)
    who:   Optional[str] = None   # stakeholder/person (3-5 words, ~80 chars)
    why:   Optional[str] = None   # purpose/goal (10-15 words, ~150 chars)
    when:  Optional[str] = None   # timeframe (3-5 words, ~80 chars, e.g. "Tháng 01/2026")

    def has_any(self) -> bool:
        return any(v is not None for v in (self.what, self.which, self.who, self.why, self.when))

    def to_dict(self) -> dict:
        return {
            "what":  self.what,
            "which": self.which,
            "who":   self.who,
            "why":   self.why,
            "when":  self.when,
        }


# ─────────────────────────────────────────────────────────────────────────────
# System prompts
# ─────────────────────────────────────────────────────────────────────────────

_QUERY_SYSTEM = """\
Bạn là bộ trích xuất metadata cho hệ thống RAG văn bản pháp quy/hành chính.
Phân tích câu hỏi và trả về JSON duy nhất với 5 tiêu chí lọc (What, Which, Who, Why, When).
CHỈ xuất JSON - không giải thích.

QUY TẮC (Noun-centric - từng cụm danh từ):
1. what   (5-10 từ, ~150 ký tự): Sự việc/đối tượng/quy trình cụ thể chính là gì?
              Ví dụ: "Chiến dịch Marketing Tết 2026", "Chính sách thưởng nhân viên"
2. which  (3-7 từ, ~100 ký tự): Thuộc phân khúc/phân loại/danh mục cụ thể nào?
              Ví dụ: "Kênh Digital - Facebook Ads", "Hợp đồng khuôn khổ"
3. who    (3-5 từ, ~80 ký tự): Cá nhân/tổ chức/tệp khách hàng nào liên quan trực tiếp?
              Ví dụ: "Phòng Marketing", "Agency X"
4. why    (10-15 từ, ~150 ký tự): Mục đích chính hoặc lý do gốc rễ là gì?
              Prefix với "Để" hoặc "Nhằm": "Để tăng nhận diện thương hiệu và doanh số 20%"
5. when   (3-5 từ, ~80 ký tự): Sự việc diễn ra vào thời điểm nào (định dạng: Tháng MM/YYYY)?
              Ví dụ: "Tháng 01/2026", "Quý 1/2026", "Năm 2023"
              Nếu không có → null.

VÍ DỤ:
Input: "Tìm công văn của Giám đốc về thưởng Tết cho nhân viên kho năm 2023"
Output:
{"what":"Công văn thưởng Tết","which":"Nhân viên kho","who":"Giám đốc","why":"Để thưởng nhân viên dịp Tết","when":"Tháng 01/2023"}
"""

_QUERY_USER = "Câu hỏi: {query}\n\nOutput JSON (What, Which, Who, Why, When):"

_DOC_SYSTEM = """\
Bạn là bộ trích xuất metadata cho văn bản pháp quy/hành chính.
Đọc nội dung và trả về JSON duy nhất (What, Which, Who, Why, When).
CHỈ xuất JSON - không markdown, không giải thích.

QUY TẮC (Noun-centric - từng cụm danh từ):
1. what   (5-10 từ, ~150 ký tự): Sự việc/đối tượng cốt lõi của văn bản là gì?
2. which  (3-7 từ, ~100 ký tự): Loại/phân khúc/danh mục văn bản?
              Ví dụ: "Thông tư hành chính", "Hợp đồng dịch vụ", "Báo cáo tài chính"
3. who    (3-5 từ, ~80 ký tự): Người ký hoặc cơ quan ban hành chính.
4. why    (10-15 từ, ~150 ký tự): Mục đích hoặc nội dung chính của văn bản.
              Prefix với "Để" hoặc "Nhằm"
5. when   (3-5 từ, ~80 ký tự): Ngày/tháng/năm ban hành. Format: Tháng MM/YYYY hoặc Năm YYYY.
              Nếu không rõ → null.

Trả về đúng một JSON object.
"""

_DOC_USER = "Nội dung văn bản (500 ký tự đầu):\n{snippet}\n\nOutput JSON (What, Which, Who, Why, When):"


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_metadata(raw: str) -> FileMetadata:
    """Parse raw LLM JSON string into a FileMetadata instance (5W noun phrases)."""
    data = safe_parse_json(raw)
    if not isinstance(data, dict):
        logger.warning("5W extraction returned non-dict: {!r}", raw[:200])
        return FileMetadata()

    def _clean(value, max_chars: int = 100) -> Optional[str]:
        """Trim and sanitize noun phrase, keeping only content within limits."""
        if not value or not isinstance(value, str):
            return None
        v = value.strip()
        # Remove common prefixes/suffixes that clarify but aren't core meaning
        v = re.sub(r'^(Để|Nhằm|Là|Được|Có)\s+', '', v, flags=re.IGNORECASE)
        v = re.sub(r'^(\*\*|##|\#)\s*', '', v)  # Remove markdown
        return v[:max_chars] if v else None

    return FileMetadata(
        what=_clean(data.get("what"), 150),
        which=_clean(data.get("which"), 100),
        who=_clean(data.get("who"), 80),
        why=_clean(data.get("why"), 150),
        when=_clean(data.get("when"), 80),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

async def extract_query_metadata(query: str) -> FileMetadata:
    """
    Extract 5W metadata from a user question.
    Used at query time to build SQL/vector filters in the media picker.
    
    Returns noun phrases optimized for keyword search.
    """
    llm = get_llm_router()
    try:
        raw = await llm.chat(
            system_prompt=_QUERY_SYSTEM,
            user_prompt=_QUERY_USER.format(query=query),
            max_tokens=150,
            temperature=0.0,
        )
        meta = _parse_metadata(raw)
        logger.debug("5W query metadata: {}", meta.to_dict())
        return meta
    except Exception as exc:
        logger.warning("5W query extraction failed ({}). Returning empty metadata.", exc)
        return FileMetadata()


async def extract_doc_metadata(full_text: str) -> FileMetadata:
    """
    Extract 5W metadata from document text at ingest time.
    Only the first 500 characters are sent to keep the call cheap.
    
    Returns noun phrases optimized for keyword search.
    """
    # Guard: handle None or non-string input
    if full_text is None:
        return FileMetadata()
    if not isinstance(full_text, str):
        full_text = str(full_text)
    
    snippet = full_text[:500].strip()
    if not snippet:
        return FileMetadata()

    llm = get_llm_router()
    try:
        raw = await llm.chat(
            system_prompt=_DOC_SYSTEM,
            user_prompt=_DOC_USER.format(snippet=snippet),
            max_tokens=150,
            temperature=0.0,
        )
        meta = _parse_metadata(raw)
        logger.debug("5W doc metadata: {}", meta.to_dict())
        return meta
    except Exception as exc:
        logger.warning("5W doc extraction failed ({}). Returning empty metadata.", exc)
        return FileMetadata()