"""
engine/chunker.py
Implements the Parent → Child chunking strategy described in the design doc.

  Parent chunk  (~1000 tokens, 150 token overlap)
    - Stored in media_chunks with parent_id = NULL
    - Provides full-paragraph context for the LLM

  Child chunk   (~256 tokens, 50 token overlap)
    - Stored in media_chunks with parent_id = <parent.id>
    - Gets embedded and stored in FAISS for semantic search

Token counting uses the CL100k_base tokeniser (compatible with most modern LLMs).
If tiktoken is unavailable, falls back to a simple word-count approximation.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Optional

from core.logging_config import logger

# ── Tokenizer Setup ──────────────────────────────────────────────────────────
try:
    import tiktoken
    _TOKENISER = tiktoken.get_encoding("cl100k_base")
    def _count_tokens(text: str) -> int:
        return len(_TOKENISER.encode(text, disallowed_special=()))
    def _get_tokens(text: str) -> list[int]:
        return _TOKENISER.encode(text, disallowed_special=())
    def _decode_tokens(tokens: list[int]) -> str:
        return _TOKENISER.decode(tokens)
except ImportError:
    logger.warning("tiktoken missing; using approx")
    def _count_tokens(text: str) -> int: return int(len(text.split()) * 2.5)

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    content: str
    chunk_index: int
    page_number: int
    char_start: int
    char_end: int
    token_count: int = field(init=False)
    checksum: str = field(init=False)
    parent_index: Optional[int] = None    # set on child chunks

    def __post_init__(self) -> None:
        self.token_count = _count_tokens(self.content)
        self.checksum = _sha256_text(self.content)


# ── Core split logic ──────────────────────────────────────────────────────────

def _recursive_split(
        text: str,
        max_tokens: int,
        max_chars: int,
        overlap: int,
        delimiters: list[str] = ["\n\n", "\n", ". ", "! ", "? ", "; ", " ", ""]
        ) -> list[str]:
    """
    Strict splitter that prioritizes the character limit to stop database warnings.

    Split strategy: when a segment would exceed either limit the split point is
    placed **before** the delimiter so the delimiter is preserved at the start
    of the next chunk.  This keeps structural markers (paragraph breaks,
    sentence-ending punctuation) intact rather than silently dropping them.
    """
    # Guard: handle None text input
    if text is None:
        logger.warning("_recursive_split called with None text, returning empty list")
        return []
    
    # Convert to string if not already
    if not isinstance(text, str):
        logger.warning("_recursive_split called with non-string type={}, converting", type(text).__name__)
        text = str(text)
    
    # 1. Base Case: both limits satisfied
    if _count_tokens(text) <= max_tokens and len(text) <= max_chars:
        return [text]

    # 2. No delimiters left → hard character cut
    if not delimiters or (len(delimiters) == 1 and delimiters[0] == ""):
        return _hard_cut_chars(text, max_chars, overlap)

    final_chunks: list[str] = []
    separator = delimiters[0]
    next_delimiters = delimiters[1:]

    # 3. Split *before* each occurrence of the separator using a zero-width
    #    lookahead so the separator stays attached to the *next* segment.
    #    e.g. "A\n\nB\n\nC" → ["A", "\n\nB", "\n\nC"]
    #    This means we never lose the delimiter when a boundary is crossed.
    if separator:
        import re as _re
        splits = _re.split(f"(?={_re.escape(separator)})", text)
    else:
        splits = [text]

    current_doc = ""

    for s in splits:
        # Attempt to accumulate into current_doc (no connector needed — the
        # separator is already the leading characters of every s except the first)
        test_doc = current_doc + s

        if _count_tokens(test_doc) <= max_tokens and len(test_doc) <= max_chars:
            # Still within limits: keep accumulating
            current_doc = test_doc
        else:
            # Exceeding limits: close the current chunk *before* this delimiter
            if current_doc:
                stripped = current_doc.strip() if current_doc else ""
                if stripped:  # Only append non-empty chunks
                    final_chunks.append(stripped)

            # Compute overlap tail from the chunk we just closed
            overlap_prefix = _get_overlap(current_doc, overlap)

            # 's' itself may be too large → recurse with the next delimiter tier
            if _count_tokens(s) > max_tokens or len(s) > max_chars:
                sub_chunks = _recursive_split(s, max_tokens, max_chars, overlap, next_delimiters)

                if sub_chunks:
                    # Prepend overlap to the first sub-chunk when it still fits
                    overlap_prep = overlap_prefix or ""
                    sub_first = sub_chunks[0] if sub_chunks and sub_chunks[0] else ""
                    first_sub = (overlap_prep + sub_first).strip() if (overlap_prep or sub_first) else ""
                    if first_sub and len(first_sub) <= max_chars:
                        sub_chunks[0] = first_sub

                    final_chunks.extend(sub_chunks[:-1])
                    current_doc = sub_chunks[-1] if sub_chunks else ""
                else:
                    current_doc = ""
            else:
                # 's' fits on its own: start a new chunk, prepending overlap.
                # The separator is already embedded at the start of 's', so we
                # place the overlap before it: "<tail of prev>\n\n<new content>"
                # Guard: if the overlap causes the new start to exceed max_chars,
                # drop the overlap so the char limit is never broken.
                overlap_prep = overlap_prefix or ""
                s_safe = s if s else ""
                candidate = (overlap_prep + s_safe).strip() if (overlap_prep or s_safe) else ""
                s_stripped = s_safe.strip() if s_safe else ""
                current_doc = candidate if candidate and len(candidate) <= max_chars else s_stripped

    if current_doc:
        stripped = current_doc.strip() if current_doc else ""
        if stripped:  # Only append non-empty chunks
            final_chunks.append(stripped)

    return [c for c in final_chunks if c]

def _get_overlap(text: str, overlap_tokens: int) -> str:
    """Hàm hỗ trợ lấy phần chồng lấn dựa trên token."""
    if not text or overlap_tokens <= 0:
        return ""
    words = text.split()
    # Ước tính số từ tương đương token (thường 1 token ~ 0.75-1 word)
    return " ".join(words[-overlap_tokens:])

def _hard_cut_chars(text: str, max_chars: int, overlap_tokens: int) -> list[str]:
    """
    A brute-force character splitter used when natural text boundaries fail.
    """
    chunks = []
    # Approximate 1 token = 4 chars for the overlap calculation
    overlap_chars = overlap_tokens * 4
    step = max_chars - overlap_chars
    
    if step <= 0:
        step = max_chars // 2  # Failsafe if overlap is too aggressive

    for i in range(0, len(text), step):
        chunk = text[i : i + max_chars]
        if chunk:
            chunks.append(chunk)
            # If the remaining text is smaller than our step, we are done
            if i + max_chars >= len(text):
                break
    return chunks
# def _split_by_tokens(
#     text: str,
#     chunk_size: int,
#     chunk_overlap: int,
#     page_number: int = 0,
#     char_offset: int = 0,
# ) -> list[Chunk]:
#     if not text.strip():
#         return []

#     # Split into paragraphs to maintain structure
#     paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
#     if not paragraphs:
#         paragraphs = [text.strip()]

#     chunks: list[Chunk] = []
#     chunk_idx = 0
#     current_paras: list[str] = []
#     current_tokens = 0

#     def _emit(paras: list[str]) -> None:
#         nonlocal chunk_idx
#         body = "\n\n".join(paras)
#         if not body.strip():
#             return
        
#         # FINAL SAFETY CHECK: Hard truncate if token count exceeds limit
#         if _count_tokens(body) > chunk_size:
#             body = _truncate_to_tokens(body, chunk_size)

#         # Approximate char positions based on the first paragraph provided
#         # (In a production env, you'd track this more granularly)
#         c_start = text.find(paras[0]) + char_offset
#         c_end = c_start + len(body)
        
#         chunks.append(Chunk(body, chunk_idx, page_number, c_start, c_end))
#         chunk_idx += 1

#     for para in paragraphs:
#         para_tokens = _count_tokens(para)
        
#         # If adding this paragraph exceeds the limit, emit current buffer
#         if current_tokens + para_tokens > chunk_size and current_paras:
#             _emit(current_paras)
#             # Simple overlap: carry over last paragraph if it fits in overlap
#             last_p = current_paras[-1]
#             if _count_tokens(last_p) <= chunk_overlap:
#                 current_paras = [last_p]
#                 current_tokens = _count_tokens(last_p)
#             else:
#                 current_paras = []
#                 current_tokens = 0

#         # If a single paragraph is larger than chunk_size, split it into sentences
#         if para_tokens > chunk_size:
#             sentences = re.split(r"(?<=[.!?])\s+", para)
#             for sent in sentences:
#                 s_tok = _count_tokens(sent)
                
#                 # Hard split it by token count directly
#                 if s_tok > chunk_size:
#                     if current_paras:
#                         _emit(current_paras)
#                         current_paras = []
#                         current_tokens = 0
                    
#                     # Force break the long string into chunk_size pieces
#                     temp_text = sent
#                     while _count_tokens(temp_text) > chunk_size:
#                         cut = _truncate_to_tokens(temp_text, chunk_size)
#                         _emit([cut])
#                         # Remove the used tokens from the temp_text
#                         consumed_len = len(cut)
#                         temp_text = temp_text[consumed_len:].strip()
                    
#                     if temp_text:
#                         current_paras.append(temp_text)
#                         current_tokens = _count_tokens(temp_text)
#                 else:
#                     if current_tokens + s_tok > chunk_size and current_paras:
#                         _emit(current_paras)
#                         current_paras = []
#                         current_tokens = 0
#                     current_paras.append(sent)
#                     current_tokens += s_tok
#         else:
#             current_paras.append(para)
#             current_tokens += para_tokens

#     if current_paras:
#         _emit(current_paras)

#     return chunks

def _sentence_split(text: str) -> list[str]:
    """Split text at sentence boundaries for Vietnamese/English."""
    import re
    # Guard: handle None or non-string input
    if text is None:
        return []
    if not isinstance(text, str):
        text = str(text)
    # Split on . ! ? followed by whitespace or end
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p and p.strip()]


# ── Public API ────────────────────────────────────────────────────────────────

@dataclass
class ChunkPair:
    """A parent chunk paired with its derived children."""
    parent: Chunk
    children: list[Chunk]


def build_chunk_pairs(
    page_texts: list,
    parent_size: int = 1000,
    parent_max_chars: int = 4000,  # Added strict char limit for parents
    parent_overlap: int = 150,
    child_size: int = 128,      # Token limit
    child_max_chars: int = 256,  # Added strict char limit
    child_overlap: int = 25,
) -> list[ChunkPair]:
    pairs: list[ChunkPair] = []
    parent_idx = 0

    for page in page_texts:
        # Parents are large (usually for context, so we allow larger char limits)
        # We set parent_max_chars to something reasonable like 4000
        parent_texts = _recursive_split(page.text, parent_size, parent_max_chars, parent_overlap)
        
        for p_text in parent_texts:
            parent_chunk = Chunk(p_text, parent_idx, page.page, page.char_offset, page.char_offset + len(p_text))
            
            # Children are now constrained by BOTH 128 tokens and 256 characters
            child_texts = _recursive_split(
                p_text, 
                max_tokens=child_size, 
                max_chars=child_max_chars, 
                overlap=child_overlap
            )
            
            children = []
            for ci, c_text in enumerate(child_texts):
                child = Chunk(c_text, ci, page.page, parent_chunk.char_start, parent_chunk.char_start + len(c_text))
                child.parent_index = parent_idx
                children.append(child)
            
            pairs.append(ChunkPair(parent=parent_chunk, children=children))
            parent_idx += 1
            
    return pairs