"""
app/services/query_service.py
Implements a 3-mode State Machine RAG pipeline:

  Mode 1 – DISCOVERY
    → Embed query → search doc_summary_index (summary-level FAISS)
    → score > 0.8  : auto-lock file → jump to Mode 3 (FOCUSED)
    → 0.5 ≤ score ≤ 0.8 : ask user to confirm → jump to Mode 2 (CONFIRMING)
    → score < 0.5  : "không tìm thấy, hỏi lại"

  Mode 2 – CONFIRMING
    → LLM classifies user reply as YES / NO / AMBIGUOUS
    → YES : lock file_id → jump to Mode 3
    → NO  : reset → stay in Mode 1
    → AMBIGUOUS : ask again

  Mode 3 – FOCUSED RAG
    → Hybrid retrieval (FAISS + FTS5) filtered strictly by locked_file_id
    → score too low → fallback to Mode 1 (ask user for new keyword)
    → score OK → generate answer via LLM
"""

import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional
from unittest import result

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from core.config import get_settings
from core.database import (
    ChatMessage,
    ChatSession,
    MediaChunk,
    MediaFile,
    MediaSimilarity,
    MessageRole,
)
from core.logging_config import logger
from db.ram_based import SearchMode, UserSession, get_user_session, set_user_session
from engine.embedder import get_embedder
from engine.faiss_store import get_faiss_store
from engine.llm_client import get_llm_generator, get_llm_router
from engine.media_picker import pick_media
from engine.metadata_extractor import extract_query_metadata
from engine.prompt_templates import RAG_SYSTEM, RAG_USER, build_context_block


# ── Data types ────────────────────────────────────────────────────────────────


@dataclass
class SourceCitation:
    source_index: int
    chunk_id: int
    parent_chunk_id: Optional[int]
    media_file_id: int
    original_name: str
    page_number: Optional[int]
    score: float
    content_preview: str  # first 200 chars of the context content


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list[SourceCitation]
    conversation_id: Optional[str] = None
    from_cache: bool = False
    category: Optional[str] = None
    hyde_query: Optional[str] = None
    elapsed_seconds: float = 0.0
    phase_timings: dict[str, float] = field(default_factory=dict)
    current_mode: str = SearchMode.DISCOVERY.value  # expose current mode to caller
    thinking: Optional[str] = None  # ← NEW: extracted thinking process


# ── Thresholds ────────────────────────────────────────────────────────────────

_SCORE_HIGH = 0.80  # cosine similarity: auto-lock file
_SCORE_MID = 0.50  # cosine similarity: ask user to confirm
_RRF_MIN = 0.005  # 0.005 - too low # minimum hybrid RRF score to be considered relevant


# ── Helper: FTS5 query sanitiser ──────────────────────────────────────────────


def _extract_thinking_from_answer(full_text: str) -> tuple[Optional[str], str]:
    """
    Extract <think>...</think> section from the answer text.

    Returns:
        (thinking_content, clean_answer) tuple
        - thinking_content: text between <think> and </think>, or None if not present
        - clean_answer: original text with thinking section removed
    """
    import re

    match = re.search(r"<think>(.*?)</think>", full_text, re.DOTALL)
    if match:
        thinking = match.group(1).strip()
        clean = re.sub(r"<think>.*?</think>\s*", "", full_text, flags=re.DOTALL).strip()
        return thinking, clean
    return None, full_text


def _prepare_fts_query(query_text: str) -> str:
    """
    Escape and format a query string for SQLite FTS5.
    Each token is wrapped in quotes with a trailing * for prefix search.
    Tokens are joined by AND for stricter matching.
    """
    clean = re.sub(r"[^\w\s\/\-\.]", "", query_text)
    tokens = [f'"{w}"*' for w in clean.split() if len(w) > 1]
    return " AND ".join(tokens) if tokens else '""'


# ── Helper: build SourceCitation list ────────────────────────────────────────


def _to_citations(context_items: list[dict]) -> list[SourceCitation]:
    return [
        SourceCitation(
            source_index=i + 1,
            chunk_id=ctx["chunk_id"],
            parent_chunk_id=ctx.get("parent_chunk_id"),
            media_file_id=ctx["media_file_id"],
            original_name=ctx.get("original_name") or "unknown",
            page_number=ctx.get("page_number"),
            score=ctx["score"],
            content_preview=ctx["content"],
        )
        for i, ctx in enumerate(context_items)
    ]


# ── Chat History ────────────────────────────────────────
async def _load_recent_history_text(
    session: AsyncSession,
    conversation_id: str,
    limit: int = 8,
) -> str:
    """Load recent turns as plain text for contextual query rewriting."""
    stmt = (
        select(ChatMessage.role, ChatMessage.content)
        .join(ChatSession, ChatSession.id == ChatMessage.session_id)
        .where(
            ChatSession.session_id == conversation_id, ChatSession.is_deleted.is_(False)
        )
        .order_by(ChatMessage.turn_index.desc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    if not rows:
        return ""

    rows = list(reversed(rows))
    lines: list[str] = []
    for role, content in rows:
        role_text = role.value if hasattr(role, "value") else str(role)
        lines.append(f"{role_text}: {content}")
    return "\n".join(lines)


async def get_conversation_history(
    session: AsyncSession,
    conversation_id: str,
    limit: int = 50,
) -> list[dict]:
    """Return latest messages of a conversation in chronological order."""
    stmt = (
        select(
            ChatMessage.id,
            ChatMessage.role,
            ChatMessage.content,
            ChatMessage.turn_index,
            ChatMessage.created_at,
        )
        .join(ChatSession, ChatSession.id == ChatMessage.session_id)
        .where(
            ChatSession.session_id == conversation_id, ChatSession.is_deleted.is_(False)
        )
        .order_by(ChatMessage.turn_index.desc())
        .limit(limit)
    )
    rows = (await session.execute(stmt)).all()
    rows = list(reversed(rows))

    result: list[dict] = []
    for row in rows:
        role = row.role.value if hasattr(row.role, "value") else str(row.role)
        result.append(
            {
                "id": row.id,
                "role": role,
                "content": row.content,
                "turn_index": row.turn_index,
                "created_at": row.created_at,
            }
        )
    return result


async def _persist_chat_turn(
    session: AsyncSession,
    conversation_id: str,
    user_id: str,
    question: str,
    answer: str,
) -> None:
    """Persist a user/assistant turn into ChatSession + ChatMessage."""
    stmt_session = (
        select(ChatSession).where(ChatSession.session_id == conversation_id).limit(1)
    )
    chat_session = (await session.execute(stmt_session)).scalar_one_or_none()
    if chat_session is None:
        numeric_user_id = int(user_id) if user_id.isdigit() else None
        chat_session = ChatSession(session_id=conversation_id, user_id=numeric_user_id)
        session.add(chat_session)
        await session.flush()

    stmt_turn = select(func.max(ChatMessage.turn_index)).where(
        ChatMessage.session_id == chat_session.id
    )
    current_max_turn = (await session.execute(stmt_turn)).scalar_one_or_none()
    next_turn = (current_max_turn + 1) if current_max_turn is not None else 0

    session.add(
        ChatMessage(
            session_id=chat_session.id,
            role=MessageRole.USER,
            content=question,
            turn_index=next_turn,
        )
    )
    session.add(
        ChatMessage(
            session_id=chat_session.id,
            role=MessageRole.ASSISTANT,
            content=answer,
            turn_index=next_turn + 1,
        )
    )
    await session.flush()


# ── Mode 1 helper: summary-level FAISS search ─────────────────────────────────


async def _search_summary_index(
    session: AsyncSession,
    query_vector,
    top_k: int = 5,
) -> list[dict]:
    """
    Searches the doc_summary_index (one vector per MediaFile representing its summary).
    Returns a list of dicts sorted by cosine similarity (descending):
      { media_file_id, original_name, score }

    The summary FAISS store maps FAISS internal IDs 1:1 with MediaFile.id.
    Vectors are normalised → inner-product == cosine similarity ∈ [0, 1].
    """
    summary_store = get_faiss_store(index_name="doc_summary")

    if summary_store.total_vectors == 0:
        logger.warning(
            "Summary FAISS index is empty – no documents have been summarised yet."
        )
        return []

    raw = summary_store.search(query_vector, top_k=top_k)  # [(file_id, score), ...]
    if not raw:
        return []

    file_ids = [r[0] for r in raw]
    score_map = {r[0]: float(r[1]) for r in raw}

    stmt = select(MediaFile.id, MediaFile.original_name).where(
        MediaFile.id.in_(file_ids)
    )
    rows = await session.execute(stmt)
    name_map = {row.id: row.original_name for row in rows}

    results = []
    for fid in file_ids:
        if fid not in name_map:
            continue
        results.append(
            {
                "media_file_id": fid,
                "original_name": name_map[fid] or f"Tài liệu #{fid}",
                "score": score_map[fid],
            }
        )

    return results


# ── Mode 2 helper: confirm/reject classifier ──────────────────────────────────


async def _classify_confirm(question: str) -> str:
    """
    Ask the LLM to classify whether the user is confirming (YES),
    rejecting (NO), or saying something unrelated (AMBIGUOUS).
    Returns one of: 'YES', 'NO', 'AMBIGUOUS'.
    """
    llm = get_llm_router()
    system = (
        "You are a binary intent classifier. "
        "Classify the user message as exactly one of: YES, NO, AMBIGUOUS. "
        "Return ONLY that single word, nothing else."
    )
    prompt = (
        f'User message: "{question}"\n\n'
        "Vietnamese affirmatives: đúng, phải, có, ok, ừ, vâng, đồng ý, chính xác, correct.\n"
        "Vietnamese negatives: không, sai, nhầm, không phải, ko.\n"
        "Classify:"
    )
    try:
        raw = await llm.chat(system_prompt=system, user_prompt=prompt)
        # Guard: handle None or non-string response
        if not raw:
            return "AMBIGUOUS"
        token = raw.strip().upper().split()[0]
        if token in ("YES", "NO", "AMBIGUOUS"):
            return token
        # Fallback: look for keywords
        if any(w in raw.upper() for w in ("YES", "ĐÚNG", "PHẢI", "CÓ")):
            return "YES"
        if any(w in raw.upper() for w in ("NO", "KHÔNG", "SAI")):
            return "NO"
        return "AMBIGUOUS"
    except Exception as exc:
        logger.warning("Confirm classifier failed ({}), defaulting to AMBIGUOUS", exc)
        return "AMBIGUOUS"


def _postprocess_citations(result: "QueryResult") -> "QueryResult":
    """
    After answer generation, keep only the sources actually cited in the
    answer text and renumber them sequentially.

    Example
    -------
    Before:
        answer  = "abc [Nguồn 1], xyz [Nguồn 3]"
        sources = [src1, src2, src3]

    After:
        answer  = "abc [Nguồn 1], xyz [Nguồn 2]"
        sources = [src1, src3]   # src2 dropped; source_index updated to 1, 2

    If the answer contains no ``[Nguồn N]`` references the result is returned
    unchanged.
    """
    if not result.sources:
        return result

    # ── 1. Collect cited 1-based indices, preserve order of first appearance ───
    seen: set[int] = set()
    cited_in_order: list[int] = []
    for m in re.finditer(r"\[Nguồn\s+(\d+)\]", result.answer):
        n = int(m.group(1))
        if n not in seen:
            seen.add(n)
            cited_in_order.append(n)

    if not cited_in_order:
        return result

    # ── 2. Build old → new mapping  (e.g. {1: 1, 3: 2}) ─────────────────────
    old_to_new: dict[int, int] = {
        old: new for new, old in enumerate(cited_in_order, start=1)
    }

    # ── 3. Filter & renumber sources ─────────────────────────────────────────
    filtered_sources = []
    for src in result.sources:
        if src.source_index in old_to_new:
            # dataclass is mutable — update in place on a shallow copy
            from dataclasses import replace as dc_replace

            filtered_sources.append(
                dc_replace(src, source_index=old_to_new[src.source_index])
            )

    # ── 4. Rewrite [Nguồn N] tags in the answer ───────────────────────────────
    def _renumber(m: re.Match) -> str:
        old = int(m.group(1))
        return f"[Nguồn {old_to_new[old]}]" if old in old_to_new else m.group(0)

    new_answer = re.sub(r"\[Nguồn\s+(\d+)\]", _renumber, result.answer)

    logger.debug(
        "postprocess_citations: {} → {} sources cited (mapping={})",
        len(result.sources),
        len(filtered_sources),
        old_to_new,
    )

    from dataclasses import replace as dc_replace

    return dc_replace(result, answer=new_answer, sources=filtered_sources)


# ── Mode 1 + 3 helper: hybrid chunk retrieval ─────────────────────────────────


async def _retrieve_chunks(
    session: AsyncSession,
    query_vector,
    query_text: str,
    top_k: int,
    top_n: int,
    media_file_id: Optional[int] = None,  # None → DISCOVERY (global), int → FOCUSED
) -> list[dict]:
    """
    Hybrid retrieval: FAISS vector search + SQLite FTS5 keyword search,
    fused via Reciprocal Rank Fusion (RRF).

    When media_file_id is provided (FOCUSED mode):
      - FAISS search is pre-filtered to chunk IDs belonging to that file
      - FTS5 query is filtered by media_file_id column

    When media_file_id is None (DISCOVERY mode):
      - Global search across all indexed chunks

    Returns context_items sorted by RRF score descending.
    """
    faiss_store = get_faiss_store()

    if faiss_store.total_vectors == 0:
        logger.warning("FAISS chunk index is empty.")
        return []

    # ── 1. Determine allowed chunk IDs (FOCUSED only) ──────────────────────────
    allowed_ids: Optional[list[int]] = None
    if media_file_id is not None:
        stmt_ids = select(MediaChunk.id).where(
            MediaChunk.media_file_id == media_file_id,
            MediaChunk.parent_id.is_not(
                None
            ),  # child chunks only (those that are embedded)
        )
        res_ids = await session.execute(stmt_ids)
        allowed_ids = res_ids.scalars().all()
        if not allowed_ids:
            logger.warning(
                "No embedded child chunks found for file_id={}", media_file_id
            )
            return []

    # ── 2. FAISS vector search ─────────────────────────────────────────────────
    if allowed_ids is not None:
        # FOCUSED: restrict FAISS search to IDs inside this file
        vector_results = faiss_store.search_by_ids(
            query_vector, allowed_ids, top_k=top_k
        )
    else:
        # DISCOVERY: unrestricted global search
        vector_results = faiss_store.search(query_vector, top_k=top_k)

    vector_ranks = {res[0]: i + 1 for i, res in enumerate(vector_results)}

    # ── 3. FTS5 keyword search ─────────────────────────────────────────────────
    fts_query = _prepare_fts_query(query_text)
    if media_file_id is not None:
        fts_stmt = text(
            """
            SELECT chunk_id FROM media_chunks_fts
            WHERE content MATCH :query AND media_file_id = :fid
            LIMIT :lim
        """
        )
        fts_res = await session.execute(
            fts_stmt,
            {
                "query": fts_query,
                "fid": media_file_id,
                "lim": top_k,
            },
        )
    else:
        fts_stmt = text(
            """
            SELECT chunk_id FROM media_chunks_fts
            WHERE content MATCH :query
            LIMIT :lim
        """
        )
        fts_res = await session.execute(fts_stmt, {"query": fts_query, "lim": top_k})

    keyword_ranks = {row[0]: i + 1 for i, row in enumerate(fts_res)}

    # ── 4. Reciprocal Rank Fusion ──────────────────────────────────────────────
    K = 60
    all_ids = set(vector_ranks) | set(keyword_ranks)
    rrf_scores = {
        cid: (1.0 / (K + vector_ranks.get(cid, 999)))
        + (1.0 / (K + keyword_ranks.get(cid, 999)))
        for cid in all_ids
    }
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    if not sorted_ids:
        return []

    # ── 5. Fetch child chunk rows + file info ──────────────────────────────────
    stmt_data = (
        select(MediaChunk, MediaFile)
        .join(MediaFile, MediaFile.id == MediaChunk.media_file_id)
        .where(MediaChunk.id.in_(sorted_ids))
    )
    rows = await session.execute(stmt_data)
    child_rows: dict[int, any] = {row.MediaChunk.id: row for row in rows.all()}

    # ── 6. Fetch parent chunks for context ────────────────────────────────────
    parent_ids = {
        child_rows[cid].MediaChunk.parent_id
        for cid in sorted_ids
        if cid in child_rows and child_rows[cid].MediaChunk.parent_id
    }
    parent_map: dict[int, str] = {}
    if parent_ids:
        res_p = await session.execute(
            select(MediaChunk).where(MediaChunk.id.in_(parent_ids))
        )
        for p in res_p.scalars():
            parent_map[p.id] = p.content

    # ── 7. Assemble context, de-duplicate by parent ────────────────────────────
    seen_parents: set[int] = set()
    context_items: list[dict] = []

    for cid in sorted_ids:
        if cid not in child_rows:
            continue
        row = child_rows[cid]
        chunk: MediaChunk = row.MediaChunk
        pid = chunk.parent_id

        if pid and pid in seen_parents:
            continue
        if pid:
            seen_parents.add(pid)

        context_items.append(
            {
                "chunk_id": chunk.id,
                "parent_chunk_id": pid,
                "media_file_id": row.MediaFile.id,
                "original_name": row.MediaFile.original_name or "unknown",
                "page_number": chunk.page_number,
                "score": rrf_scores[cid],
                "content": parent_map.get(pid, chunk.content) if pid else chunk.content,
            }
        )

        if len(context_items) >= top_n:
            break

    logger.debug(
        "retrieve_chunks: mode={} file_id={} → {} items (top_n={})",
        "FOCUSED" if media_file_id else "DISCOVERY",
        media_file_id,
        len(context_items),
        top_n,
    )
    return context_items


_MAX_EXPAND_LEVELS = 3  # BFS depth limit before fallback to DISCOVERY
_EXPAND_TOP_N = 2  # neighbors to visit per node per BFS level


async def _get_neighbors(
    session: AsyncSession,
    file_id: int,
    exclude: set[int],
    top_n: int = _EXPAND_TOP_N,
) -> list[int]:
    """
    Return the top-N most similar file IDs adjacent to file_id in
    media_similarity, excluding already-visited IDs.
    """
    from sqlalchemy import or_

    stmt = (
        select(MediaSimilarity)
        .where(
            or_(
                MediaSimilarity.media1_id == file_id,
                MediaSimilarity.media2_id == file_id,
            )
        )
        .order_by(MediaSimilarity.score.desc())
        .limit(top_n * 2)  # fetch extra, then exclude visited
    )
    rows = (await session.execute(stmt)).scalars().all()
    result = []
    for row in rows:
        neighbor = row.media2_id if row.media1_id == file_id else row.media1_id
        if neighbor not in exclude:
            result.append(neighbor)
            if len(result) >= top_n:
                break
    return result


async def _multi_file_retrieve_chunks(
    session: AsyncSession,
    query_vector,
    query_text: str,
    file_ids: list[int],
    top_k: int,
    top_n: int,
) -> list[dict]:
    """
    Retrieve chunks from multiple files, merge & rerank results.

    Args:
        file_ids: List of media_file_ids to search (e.g., [id1, id2, id3])

    Returns:
        Merged context_items from all files, sorted by RRF score, deduplicated by parent
    """
    s = get_settings()
    all_context: dict[int, dict] = {}  # parent_id → context item (latest wins)

    # Retrieve from each file
    for file_id in file_ids:
        context_items = await _retrieve_chunks(
            session=session,
            query_vector=query_vector,
            query_text=query_text,
            top_k=top_k,
            top_n=top_k * 3,  # Get more per file to allow merging
            media_file_id=file_id,
        )

        logger.debug(
            "Multi-file retrieve: file_id={} → {} chunks", file_id, len(context_items)
        )

        # Merge into all_context (deduplicate by parent)
        for ctx in context_items:
            pid = ctx.get("parent_chunk_id")
            if pid:
                # Keep highest RRF score
                if pid not in all_context or ctx["score"] > all_context[pid]["score"]:
                    all_context[pid] = ctx
            else:
                # No parent → keep
                chunk_id = ctx["chunk_id"]
                if chunk_id not in all_context:
                    all_context[chunk_id] = ctx

    # Rerank merged results
    merged = list(all_context.values())
    merged_sorted = sorted(merged, key=lambda x: x["score"], reverse=True)[:top_n]

    logger.info(
        "Multi-file retrieve: merged {} items from {} files (top_n={})",
        len(merged_sorted),
        len(file_ids),
        top_n,
    )

    return merged_sorted


async def _rerank_frontier(
    file_ids: list[int],
    query_vector,
) -> list[int]:
    """
    Re-order file_ids by descending cosine similarity of their summary vectors
    to the current query.  Falls back to the original order on any error.
    """
    if len(file_ids) <= 1:
        return list(file_ids)
    try:
        summary_store = get_faiss_store(index_name="doc_summary")
        # search_by_ids returns [(id, score), ...] restricted to the given IDs
        scored = summary_store.search_by_ids(
            query_vector, file_ids, top_k=len(file_ids)
        )
        reranked = [fid for fid, _ in sorted(scored, key=lambda x: x[1], reverse=True)]
        # Append any IDs that were not scored (shouldn't happen, but be safe)
        missing = [fid for fid in file_ids if fid not in reranked]
        return reranked + missing
    except Exception as exc:
        logger.warning("_rerank_frontier failed ({}), keeping original order", exc)
        return list(file_ids)


async def _focused_rag_with_expansion(
    session: AsyncSession,
    question: str,
    query_vector,
    seed_file_ids: list[int],  # ← Changed: now a LIST of seed files
    seed_file_name: str,  # Name of best file (for logging)
    user_state,
    session_key: str,
    conversation_id: str,
    timings: dict,
    t_total: float,
) -> "QueryResult | None":
    """
    FOCUSED retrieval with BFS neighbor expansion and progressive inner probing.

    Algorithm
    ---------
    Pre-loop
      • Start frontier from the session's saved top_k_file_ids (already expanded
        in previous queries) rather than the bare seed list.
      • Rerank that frontier by summary-level cosine similarity to the current
        query so the best candidates are always tried first.
      • Resume from user_state.current_level (the highest BFS level the session
        has already reached) — this is the *floor*, not a ceiling.

    Outer loop  (BFS levels: current_level … _MAX_EXPAND_LEVELS)
      For each level, instead of querying all frontier files at once, use a
      multiplicative inner probe:

        probe 1   →  frontier[:1]          (1 file)
        probe 2   →  frontier[:1×3]        (3 files)
        probe 3   →  frontier[:1×3×3]      (9 files)
        …

      At the first probe whose top chunk score ≥ _RRF_MIN → generate answer.
      If no probe succeeds → expand BFS to neighbors, rerank, advance level.

    BFS layout
      Level 0 → saved/seeded files (reranked)
      Level 1 → neighbors of level-0 files (reranked)
      Level 2 → neighbors of level-1 files (reranked)
      > _MAX_EXPAND_LEVELS → return None
    """
    s = get_settings()

    # ── Restore saved frontier or fall back to fresh seeds ────────────────────
    saved_ids: list[int] = list(user_state.top_k_file_ids or seed_file_ids)
    # Include seeds so we never lose the anchor documents
    combined = saved_ids + [fid for fid in seed_file_ids if fid not in saved_ids]
    visited: set[int] = set(combined)

    # ── Pre-loop: rerank frontier by relevance to this query ─────────────────
    t0 = time.perf_counter()
    frontier: list[int] = combined  # ← TEMP: skip reranking to isolate its effect
    # ── Resume from the highest level previously reached ─────────────────────
    level: int = user_state.current_level

    if level == _MAX_EXPAND_LEVELS - 1:
        frontier: list[int] = await _rerank_frontier(combined, query_vector)
        timings["frontier_rerank"] = round(time.perf_counter() - t0, 3)

        # Persist reranked order immediately so the next call inherits it
        user_state.top_k_file_ids = frontier
        set_user_session(session_key, user_state)
        logger.info(
            "Reranked frontier ({}): {}",
            len(frontier),
            frontier,
        )

    while frontier and level < _MAX_EXPAND_LEVELS:
        logger.info("BFS level {}: frontier={}", level, frontier)

        # ── Inner probe: 1 → 1×3 → 1×3×3 … files from ranked frontier ───────
        probe_size = 1
        probe_idx = 0

        while probe_size <= len(frontier):
            batch = frontier[:probe_size]
            logger.info(
                "Level {} probe {}: querying {} file(s): {}",
                level,
                probe_idx,
                len(batch),
                batch,
            )

            t0 = time.perf_counter()
            try:
                context_items = await _multi_file_retrieve_chunks(
                    session=session,
                    query_vector=query_vector,
                    query_text=question,
                    file_ids=batch,
                    top_k=s.FAISS_TOP_K,
                    top_n=s.PARENT_CONTEXT_TOP_N,
                )
            except Exception as exc:
                logger.warning(
                    "Multi-file retrieve failed at probe {}: {}", probe_idx, exc
                )
                context_items = []
            timings[f"retrieval_L{level}_p{probe_idx}"] = round(
                time.perf_counter() - t0, 3
            )

            top_score = context_items[0]["score"] if context_items else 0.0
            if (
                context_items
                and top_score >= _RRF_MIN
                and len(context_items) == s.PARENT_CONTEXT_TOP_N
            ):
                logger.info(
                    "Level {} probe {}: ✓ score={:.4f} chunks={} — generating answer",
                    level,
                    probe_idx,
                    top_score,
                    len(context_items),
                )

                t0 = time.perf_counter()
                answer, thinking = await _generate_answer(
                    session,
                    question,
                    context_items,
                )
                timings["generation"] = round(time.perf_counter() - t0, 3)

                user_state.current_level = level
                set_user_session(session_key, user_state)

                raw_result = QueryResult(
                    question=question,
                    answer=answer,
                    conversation_id=conversation_id,
                    thinking=thinking,
                    sources=_to_citations(context_items),
                    elapsed_seconds=round(time.perf_counter() - t_total, 3),
                    phase_timings=timings,
                    current_mode=user_state.mode.value,
                )
                return _postprocess_citations(raw_result)

            logger.debug(
                "Level {} probe {}: ✗ score={:.4f}",
                level,
                probe_idx,
                top_score,
            )
            probe_size *= 3
            probe_idx += 1

        # All probes at this level exhausted — record depth and expand BFS
        user_state.current_level = level
        set_user_session(session_key, user_state)

        next_frontier: list[int] = []
        for file_id in frontier:
            for n in await _get_neighbors(session, file_id, visited):
                if n not in visited and n not in next_frontier:
                    next_frontier.append(n)
                    visited.add(n)

        if not next_frontier:
            logger.info("No more BFS neighbors after level {}", level)
            break

        # Rerank new neighbors before advancing
        t0 = time.perf_counter()
        next_frontier = await _rerank_frontier(next_frontier, query_vector)
        timings[f"frontier_rerank_L{level+1}"] = round(time.perf_counter() - t0, 3)

        logger.info(
            "Level {}: expanding → {} neighbors: {}",
            level,
            len(next_frontier),
            next_frontier,
        )
        frontier = next_frontier
        # Accumulate all visited file IDs so future queries remember them
        user_state.top_k_file_ids = list(
            dict.fromkeys((user_state.top_k_file_ids or []) + frontier)
        )
        set_user_session(session_key, user_state)
        level += 1

    logger.info("All BFS expansion levels exhausted (reached level {})", level)
    return None


# ── Focused RAG helper (dùng chung cho cả auto-lock và sau CONFIRMING) ────────


async def _focused_rag_answer(
    session: AsyncSession,
    question: str,
    query_vector,
    locked_file_id: int,
    locked_file_name: str,
    top_k_file_ids: list[int],
    user_state,
    session_key: str,
    conversation_id: str,
    timings: dict,
    t_total: float,
) -> Optional[QueryResult]:
    """
    Wrapper: attempt focused retrieval with BFS neighbor expansion.
    Returns None when all expansion levels are exhausted.
    """
    if not top_k_file_ids:
        top_k_file_ids = [locked_file_id]

    return await _focused_rag_with_expansion(
        session=session,
        question=question,
        query_vector=query_vector,
        seed_file_ids=top_k_file_ids,
        seed_file_name=locked_file_name,
        user_state=user_state,
        session_key=session_key,
        conversation_id=conversation_id,
        timings=timings,
        t_total=t_total,
    )


# ── Generation helper ─────────────────────────────────────────────────────────


async def _generate_answer(
    session: AsyncSession,
    question: str,
    context_items: list[dict],
) -> tuple[str, Optional[str]]:
    """Call LLM with assembled context.

    Returns
    -------
    (answer, thinking)
      answer  – clean response text (thinking block stripped)
      thinking – extracted <think>…</think> content, or None
    """
    context_block = build_context_block(context_items)
    llm_gen = get_llm_generator()
    full_response = await llm_gen.chat(
        system_prompt=RAG_SYSTEM,
        user_prompt=RAG_USER.substitute(context=context_block, question=question),
        temperature=0.2,
    )

    thinking, answer = _extract_thinking_from_answer(full_response)
    return answer, thinking


# ── Public entry point ────────────────────────────────────────────────────────


async def answer_query(
    session: AsyncSession,
    question: str,
    user_id: str = "default",
    conversation_id: Optional[str] = None,
    call_again_enabled: bool = True,
    previous_level: Optional[int] = None,
    _skip_persist: bool = False,
) -> QueryResult:
    """
    3-mode state-machine RAG router.

    After the pipeline returns a real answer (one with sources), self-evaluation
    is performed using the fast router LLM:

      good      → return as-is
      bad       → reset state to DISCOVERY, return error message
      ambiguous → if call_again_enabled=True: reset state and retry once
                  (call_again_enabled=False on the recursive call to prevent loop)
                  if call_again_enabled=False: return apology, reset to DISCOVERY

    Caller should always read `QueryResult.current_mode` to know the
    resulting state so it can be displayed in the UI if desired.
    """
    t_total = time.perf_counter()
    s = get_settings()
    timings: dict[str, float] = {}
    resolved_conversation_id = conversation_id or str(uuid.uuid4())
    session_key = f"{user_id}:{resolved_conversation_id}"
    user_state: UserSession = get_user_session(session_key)

    original_question = question.strip()
    rewritten_question = original_question
    history_text = await _load_recent_history_text(
        session=session,
        conversation_id=resolved_conversation_id,
        limit=8,
    )
    if history_text and user_state.mode != SearchMode.CONFIRMING:
        try:
            rewritten = await get_llm_router().rewrite_contextual_query(
                history=history_text,
                query=original_question,
            )
            if rewritten:
                rewritten_question = rewritten
        except Exception as exc:
            logger.debug("Skip contextual rewrite due to error: {}", exc)

    question = rewritten_question.lower()

    async def _quick_result(answer: str, sources: list | None = None) -> QueryResult:
        """Return a QueryResult without going through full RAG."""
        set_user_session(session_key, user_state)
        return QueryResult(
            question=question,
            answer=answer,
            sources=sources or [],
            conversation_id=resolved_conversation_id,
            elapsed_seconds=round(time.perf_counter() - t_total, 3),
            phase_timings=timings,
            current_mode=user_state.mode.value,
        )

    async def _persist_and_return(result: QueryResult) -> QueryResult:
        """Single persistence point — only the outermost call writes to DB."""
        if not _skip_persist:
            await _persist_chat_turn(
                session=session,
                conversation_id=resolved_conversation_id,
                user_id=user_id,
                question=original_question,
                answer=result.answer,
            )
            await session.commit()
        return result

    def _reset_to_discovery() -> None:
        """Full state wipe → DISCOVERY."""
        user_state.mode = SearchMode.DISCOVERY
        user_state.current_level = 0
        user_state.top_k_file_ids = None
        user_state.locked_file_id = None
        user_state.pending_file_id = None
        user_state.pending_file_name = None
        user_state.pending_question = None
        set_user_session(session_key, user_state)

    async def _eval_and_branch(
        result: QueryResult, query_vector: Optional[list[float]] = None
    ) -> QueryResult:
        """
        Self-evaluate a real RAG answer (one with sources) and branch:

          good      → return as-is
          bad       → reset to DISCOVERY, return error message
          ambiguous → if call_again_enabled: reset + retry once (call_again_enabled=False)
                      else: reset + return apology
        """
        # Skip eval for conversational quick_results (no sources)
        if not result.sources:
            return result

        t0 = time.perf_counter()
        llm_router = get_llm_router()
        evaluation = await llm_router.evaluate(question=question, answer=result.answer)
        timings["self_eval"] = round(time.perf_counter() - t0, 3)
        logger.info(
            "Self-eval → {} (call_again_enabled={})", evaluation, call_again_enabled
        )

        if evaluation == "good":
            return result

        if evaluation == "bad":
            logger.warning("Self-eval=bad — checking for retry possibility")
            logger.info(
                "user_state.current_level={}, previous_level={}",
                user_state.current_level,
                previous_level,
            )
            logger.info(
                "Retry condition: {}",
                user_state.current_level < _MAX_EXPAND_LEVELS - 1
                and (
                    previous_level is None or user_state.current_level != previous_level
                ),
            )
            if user_state.current_level < _MAX_EXPAND_LEVELS - 1 and (
                previous_level is None or user_state.current_level != previous_level
            ):
                # shake up the frontier to try different files first on retry
                user_state.top_k_file_ids = await _rerank_frontier(
                    user_state.top_k_file_ids or [], query_vector=query_vector
                )  # Optional: reshuffle frontier to try different files first
                set_user_session(session_key, user_state)
                return await answer_query(
                    session=session,
                    question=question,
                    user_id=user_id,
                    conversation_id=resolved_conversation_id,
                    call_again_enabled=True,
                    previous_level=user_state.current_level,
                    _skip_persist=True,
                )
            # max expansion levels already reached — reset to DISCOVERY
            logger.warning("Self-eval=bad — resetting to DISCOVERY")
            _reset_to_discovery()
            # return _quick_result(
            #     "Xin lỗi, câu trả lời tôi tạo ra có vẻ không chính xác. "
            #     "Mời bạn thử diễn đạt lại câu hỏi hoặc cung cấp từ khóa cụ thể hơn."
            # )
            # New discovery reach with the bad question as a seed to hopefully get better results on retry
            answer = await answer_query(
                session=session,
                question=question,
                user_id=user_id,
                conversation_id=resolved_conversation_id,
                _skip_persist=True,
            )
            return answer

        # evaluation == "ambiguous"
        if call_again_enabled:
            logger.info("Self-eval=ambiguous — resetting state and retrying once")
            # shake up the frontier to try different files first on retry
            user_state.top_k_file_ids = await _rerank_frontier(
                user_state.top_k_file_ids or [], query_vector=None
            )  # Optional: reshuffle frontier to try different files first
            set_user_session(session_key, user_state)
            return await answer_query(
                session=session,
                question=question,
                user_id=user_id,
                conversation_id=resolved_conversation_id,
                call_again_enabled=False,
                _skip_persist=True,
            )
        else:
            logger.info("Self-eval=ambiguous after retry — returning apology")
            _reset_to_discovery()
            return await _quick_result(
                "Xin lỗi, tôi chưa tìm được câu trả lời chính xác cho câu hỏi của bạn. "
                "Có thể tài liệu liên quan chưa được truy xuất đúng. "
                "Mời bạn thử diễn đạt lại câu hỏi hoặc cung cấp thêm từ khóa cụ thể."
            )

    # ═══════════════════════════════════════════════════════════════════════════
    # MODE 2: CONFIRMING — đang chờ user xác nhận tài liệu
    # ═══════════════════════════════════════════════════════════════════════════
    if user_state.mode == SearchMode.CONFIRMING:
        t0 = time.perf_counter()
        decision = await _classify_confirm(question)
        timings["confirm_classify"] = round(time.perf_counter() - t0, 3)
        logger.info("CONFIRMING → decision={}", decision)

        if decision == "YES":
            # Chốt file, chuyển sang FOCUSED
            user_state.mode = SearchMode.FOCUSED
            user_state.locked_file_id = user_state.pending_file_id
            locked_name = user_state.pending_file_name
            locked_id = user_state.pending_file_id
            user_state.pending_file_id = None
            user_state.pending_file_name = None

            # Nếu có câu hỏi tồn đọng → trả lời ngay, không bắt user hỏi lại
            deferred = user_state.pending_question
            user_state.pending_question = None

            if deferred:
                logger.info(
                    "CONFIRMING YES → answering deferred question: {!r}", deferred[:80]
                )
                t0 = time.perf_counter()
                embedder = get_embedder()
                deferred_vector = embedder.encode_single(deferred, normalize=True)
                timings["embedding"] = round(time.perf_counter() - t0, 3)

                result = await _focused_rag_answer(
                    session=session,
                    question=deferred,
                    query_vector=deferred_vector,
                    locked_file_id=locked_id,
                    locked_file_name=locked_name,
                    top_k_file_ids=user_state.top_k_file_ids,
                    user_state=user_state,
                    session_key=session_key,
                    conversation_id=resolved_conversation_id,
                    timings=timings,
                    t_total=t_total,
                )
                if result:
                    return await _persist_and_return(result)
                # Chunk score quá thấp dù summary match — fallback
                user_state.mode = SearchMode.DISCOVERY
                user_state.locked_file_id = None
                return await _persist_and_return(
                    await _quick_result(
                        f"✅ Đã khóa tài liệu **'{locked_name}'** nhưng không tìm thấy nội dung "
                        f"phù hợp với câu hỏi của bạn. Mời bạn thử diễn đạt lại."
                    )
                )

            # Không có câu tồn đọng → chỉ thông báo đã chốt, mời hỏi
            return await _persist_and_return(
                await _quick_result(
                    f"✅ Đã khóa tài liệu: **'{locked_name}'**. "
                    f"Mời bạn đặt câu hỏi về nội dung văn bản này."
                )
            )

        if decision == "NO":
            # Reset về DISCOVERY, xoá luôn câu tồn đọng
            user_state.mode = SearchMode.DISCOVERY
            user_state.pending_file_id = None
            user_state.pending_file_name = None
            user_state.pending_question = None
            return await _persist_and_return(
                await _quick_result(
                    "Tôi đã hiểu. Mời bạn cung cấp từ khóa hoặc câu hỏi khác "
                    "để tôi tìm kiếm lại từ đầu."
                )
            )

        # AMBIGUOUS — hỏi lại
        return await _persist_and_return(
            await _quick_result(
                f"Xin hãy trả lời **'Đúng'** hoặc **'Không'** — "
                f"tài liệu tôi tìm thấy là: '{user_state.pending_file_name}'."
            )
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # MODE 3: FOCUSED — đã chốt file, truy vấn sâu
    # ═══════════════════════════════════════════════════════════════════════════
    if user_state.mode == SearchMode.FOCUSED:
        logger.info("FOCUSED on file_id={}", user_state.locked_file_id)

        t0 = time.perf_counter()
        embedder = get_embedder()
        query_vector = embedder.encode_single(question, normalize=True)
        timings["embedding"] = round(time.perf_counter() - t0, 3)

        result = await _focused_rag_answer(
            session=session,
            question=question,
            query_vector=query_vector,
            top_k_file_ids=user_state.top_k_file_ids,
            locked_file_id=user_state.locked_file_id,
            locked_file_name=str(user_state.locked_file_id),
            user_state=user_state,
            session_key=session_key,
            conversation_id=resolved_conversation_id,
            timings=timings,
            t_total=t_total,
        )
        if result:
            return await _persist_and_return(
                await _eval_and_branch(result, query_vector=query_vector)
            )
        logger.info("FOCUSED fallback: score too low, resetting to DISCOVERY")
        _reset_to_discovery()
        return await _persist_and_return(
            await answer_query(
                session=session,
                question=question,
                user_id=user_id,
                conversation_id=resolved_conversation_id,
                call_again_enabled=False,
                _skip_persist=True,
            )
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # MODE 1: DISCOVERY — chưa chọn tài liệu, tìm trên summary index
    # ═══════════════════════════════════════════════════════════════════════════
    # (user_state.mode == SearchMode.DISCOVERY)
    logger.info("DISCOVERY search for: {!r}", question[:80])

    # ── 1a. Embed câu hỏi ─────────────────────────────────────────────────────
    t0 = time.perf_counter()
    embedder = get_embedder()
    query_vector = embedder.encode_single(question, normalize=True)
    timings["embedding"] = round(time.perf_counter() - t0, 3)

    # ── 1b. Extract 5WH metadata from the question ────────────────────────────
    t0 = time.perf_counter()
    query_meta = await extract_query_metadata(question)
    timings["metadata_extract"] = round(time.perf_counter() - t0, 3)
    logger.debug("5WH from question: {}", query_meta.to_dict())

    # ── 1c. 5WH Media Picker: SQL filter → vector rerank → top-5 ──────────────
    t0 = time.perf_counter()
    summary_hits = await pick_media(
        session=session,
        query_vector=query_vector,
        meta=query_meta,
        top_k=3,
    )
    timings["media_picker"] = round(time.perf_counter() - t0, 3)

    if not summary_hits:
        return await _persist_and_return(
            await _quick_result(
                "Không tìm thấy tài liệu nào liên quan. "
                "Vui lòng thử lại với từ khóa hoặc tên tài liệu cụ thể hơn."
            )
        )

    best = summary_hits[0]
    best_score: float = best["score"]
    best_file_id: int = best["media_file_id"]
    best_file_name: str = best["original_name"]
    # Save top-3 to session
    top_3_ids = [hit["media_file_id"] for hit in summary_hits[:3]]
    user_state.top_k_file_ids = top_3_ids

    logger.info(
        "DISCOVERY best hit: '{}' (file_id={}, score={:.3f}, sql={:.3f}, vec={:.3f})",
        best_file_name,
        best_file_id,
        best_score,
        best.get("sql_score", 0),
        best.get("vector_score", 0),
    )

    # ── Score > 0.8: tự động chuyển sang FOCUSED ──────────────────────────────
    if best_score > _SCORE_HIGH:
        logger.info(
            "Score {:.3f} > {:.1f} → auto-lock → FOCUSED", best_score, _SCORE_HIGH
        )
        user_state.mode = SearchMode.FOCUSED
        user_state.locked_file_id = best_file_id

        result = await _focused_rag_answer(
            session=session,
            question=question,
            query_vector=query_vector,
            locked_file_id=best_file_id,
            locked_file_name=best_file_name,
            top_k_file_ids=user_state.top_k_file_ids,
            user_state=user_state,
            session_key=session_key,
            conversation_id=resolved_conversation_id,
            timings=timings,
            t_total=t_total,
        )
        if result:
            return await _persist_and_return(await _eval_and_branch(result))
        user_state.mode = SearchMode.DISCOVERY
        user_state.locked_file_id = None
        return await _persist_and_return(
            await _quick_result(
                f"Tìm thấy tài liệu '{best_file_name}' nhưng không trích xuất được nội dung phù hợp. "
                "Vui lòng thử lại với câu hỏi cụ thể hơn."
            )
        )

    logger.info("Score: {:.3f} → CONFIRMING", best_score)
    user_state.mode = SearchMode.CONFIRMING
    user_state.pending_file_id = best_file_id
    user_state.pending_file_name = best_file_name
    user_state.pending_question = question
    return await _persist_and_return(
        await _quick_result(
            f"Tôi tìm thấy tài liệu **'{best_file_name}'** có vẻ liên quan đến câu hỏi của bạn. "
            "Có phải bạn muốn hỏi về tài liệu này không? (Đúng / Không)"
        )
    )
