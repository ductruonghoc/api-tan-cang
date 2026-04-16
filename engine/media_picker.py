"""
engine/media_picker.py
5W Media Picker — unified hybrid scoring.

Pipeline
--------
  User query
      │
      ▼
  LLM  → FileMetadata (who / how / why / when / which)
      │
      ▼
  Summary FAISS search  →  top-N candidates + cosine scores
      │
      ▼
  DB fetch  →  5W columns for each candidate
      │
      ▼
  Per-candidate hybrid score
      │   wh_score    = matched_fields / active_query_fields  ∈ [0, 1]
      │   hybrid_score = wh_score × WH_WEIGHT + vector_score × VECTOR_WEIGHT
      │   (optionally boosted by doc_priority)
      ▼
  Top-K results  →  { media_file_id, original_name, score, wh_score, vector_score }

No pre-filter stage, no rerank stage — one linear pass over the vector
search results.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from core.database import MediaFile
from core.logging_config import logger
from engine.metadata_extractor import FileMetadata
from engine.faiss_store import get_faiss_store


# ─────────────────────────────────────────────────────────────────────────────
# Tunable constants
# ─────────────────────────────────────────────────────────────────────────────

WH_WEIGHT     = 0.40   # weight for 5W field-match score
VECTOR_WEIGHT = 0.60   # weight for cosine similarity (summary FAISS)
VECTOR_POOL   = 20     # how many candidates to pull from FAISS before scoring
FINAL_TOP_K   = 5      # results returned to the caller

# Per-field weights within the 5W match score (must sum to 1.0)
# Framework: What, Which, Who, Why, When (noun phrases)
_FIELD_WEIGHTS = {
    "what":   0.30,   # main entity/event — high discriminating power
    "which":  0.25,   # category/classification (includes doc type)
    "who":    0.25,   # stakeholder/authority
    "when":   0.15,   # timeframe proximity
    "why":    0.05,   # purpose/goal keywords
}

# Date matching: full score within WHEN_EXACT_DAYS, linear decay to 0 at WHEN_MAX_DAYS
_WHEN_EXACT_DAYS = 30
_WHEN_MAX_DAYS   = 365


# ─────────────────────────────────────────────────────────────────────────────
# WH match scoring (pure Python, no DB needed)
# ─────────────────────────────────────────────────────────────────────────────

def _match_what(query_val: str, doc_val: Optional[str]) -> float:
    """Token overlap: main entity/event matching (noun-centric)."""
    if not doc_val:
        return 0.0
    tokens = [t.lower() for t in query_val.split() if len(t) > 1]
    if not tokens:
        return 0.0
    hay = doc_val.lower()
    matched = sum(1 for t in tokens if t in hay)
    return matched / len(tokens)


def _match_which(query_val: str, doc_val: Optional[str]) -> float:
    """Token overlap: category/classification matching."""
    if not doc_val:
        return 0.0
    tokens = [t.lower() for t in query_val.split() if len(t) > 1]
    if not tokens:
        return 0.0
    hay = doc_val.lower()
    matched = sum(1 for t in tokens if t in hay)
    return matched / len(tokens)


def _match_who(query_val: str, doc_val: Optional[str]) -> float:
    """Substring match (query contained in doc field or vice versa)."""
    if not doc_val:
        return 0.0
    q, d = query_val.lower(), doc_val.lower()
    return 1.0 if (q in d or d in q) else 0.0


def _match_when(query_val: str, doc_val: Optional[str]) -> float:
    """
    Proximity score: 1.0 within 30 days, linear decay to 0.0 at 365 days.
    """
    if not doc_val:
        return 0.0
    try:
        q_date = date.fromisoformat(query_val)
        d_date = date.fromisoformat(doc_val)
        delta  = abs((q_date - d_date).days)
        if delta <= _WHEN_EXACT_DAYS:
            return 1.0
        if delta >= _WHEN_MAX_DAYS:
            return 0.0
        return 1.0 - (delta - _WHEN_EXACT_DAYS) / (_WHEN_MAX_DAYS - _WHEN_EXACT_DAYS)
    except ValueError:
        return 0.0


def _match_tokens(query_val: str, doc_val: Optional[str]) -> float:
    """Token overlap ratio: matched_tokens / query_tokens."""
    if not doc_val:
        return 0.0
    tokens = [t.lower() for t in query_val.split() if len(t) > 1]
    if not tokens:
        return 0.0
    hay = doc_val.lower()
    matched = sum(1 for t in tokens if t in hay)
    return matched / len(tokens)


# Map each field name to its matcher function (5W framework)
_MATCHERS = {
    "what":  _match_what,
    "which": _match_which,
    "who":   _match_who,
    "when":  _match_when,
    "why":   _match_tokens,
}


def compute_wh_score(query_meta: FileMetadata, doc: MediaFile) -> tuple[float, int]:
    """
    Compute the 5W match score between query metadata and a document's stored
    5W fields.

    Returns
    -------
    (wh_score, active_fields)
        wh_score     : weighted sum of per-field match scores, normalised by
                       the total weight of *active* query fields (those that
                       are not None).  Result in [0.0, 1.0].
        active_fields: number of 5W fields present in the query metadata.
                       0 means no metadata was extracted — caller should rely
                       purely on vector similarity.
    """
    # 5W metadata: What, Which, Who, Why, When (noun phrases)
    query_values = {
        "what":  query_meta.what,
        "which": query_meta.which,
        "who":   query_meta.who,
        "why":   query_meta.why,
        "when":  query_meta.when,
    }
    doc_values = {
        "what":  doc.meta_what,
        "which": doc.meta_which,
        "who":   doc.meta_who,
        "why":   doc.meta_why,
        "when":  doc.meta_when,
    }

    active_weight  = 0.0  # total weight of fields present in the query
    matched_weight = 0.0  # weighted contribution of matched fields

    for field, q_val in query_values.items():
        if q_val is None:
            continue
        w = _FIELD_WEIGHTS[field]
        active_weight  += w
        matched_weight += w * _MATCHERS[field](q_val, doc_values[field])

    if active_weight == 0.0:
        return 0.0, 0

    return matched_weight / active_weight, sum(1 for v in query_values.values() if v is not None)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────

async def pick_media(
    session: AsyncSession,
    query_vector: np.ndarray,
    meta: FileMetadata,
    top_k: int = FINAL_TOP_K,
    vector_pool: int = VECTOR_POOL,
) -> list[dict]:
    """
    Score and rank candidate documents using a single hybrid formula:

        hybrid_score = wh_score × WH_WEIGHT + vector_score × VECTOR_WEIGHT

    where wh_score is the normalised weighted field-match count from compute_wh_score().

    Parameters
    ----------
    session      : active AsyncSession
    query_vector : L2-normalised query embedding (shape: [dim])
    meta         : 5W metadata extracted from the user query
    top_k        : number of final results to return
    vector_pool  : how many FAISS candidates to retrieve before scoring

    Returns
    -------
    List of dicts sorted by hybrid_score descending:
      {
        media_file_id : int,
        original_name : str,
        score         : float,   # hybrid_score
        wh_score      : float,
        vector_score  : float,
        wh_fields     : int,     # active 5W fields in the query
      }
    """
    summary_store = get_faiss_store(index_name="doc_summary")

    if summary_store.total_vectors == 0:
        logger.warning("5WH picker: summary FAISS index is empty.")
        return []

    # ── 1. Vector search: get pool of candidates + cosine scores ──────────────
    raw_hits = summary_store.search(query_vector, top_k=vector_pool)
    if not raw_hits:
        return []

    file_ids   = [fid for fid, _       in raw_hits]
    vscore_map = {fid: float(score)    for fid, score in raw_hits}

    # ── 2. Fetch 5WH columns for all candidates in one query ──────────────────
    stmt = select(MediaFile).where(MediaFile.id.in_(file_ids))
    rows = (await session.execute(stmt)).scalars().all()
    doc_map: dict[int, MediaFile] = {doc.id: doc for doc in rows}

    # ── 3. Score every candidate with the unified hybrid formula ──────────────
    results: list[dict] = []

    for fid in file_ids:
        doc = doc_map.get(fid)
        if doc is None:
            continue

        vscore   = vscore_map[fid]
        priority = float(getattr(doc, "doc_priority", 1.0) or 1.0)

        wh_score, active_fields = compute_wh_score(meta, doc)

        # No query metadata → degrade gracefully to pure vector similarity
        if active_fields == 0:
            hybrid = vscore
        else:
            hybrid = wh_score * WH_WEIGHT + vscore * VECTOR_WEIGHT

        # doc_priority is a multiplicative boost (1.0 = neutral)
        hybrid = min(hybrid * priority, 1.0)

        results.append({
            "media_file_id": fid,
            "original_name": doc.original_name or f"Doc #{fid}",
            "score":         round(hybrid,   4),
            "wh_score":      round(wh_score, 4),
            "vector_score":  round(vscore,   4),
            "wh_fields":     active_fields,
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    final = results[:top_k]

    logger.info(
        "5WH picker: pool={} → top {} | best='{}' "
        "score={:.3f} (wh={:.3f} vec={:.3f} fields={})",
        len(raw_hits),
        len(final),
        final[0]["original_name"] if final else "—",
        final[0]["score"]         if final else 0.0,
        final[0]["wh_score"]      if final else 0.0,
        final[0]["vector_score"]  if final else 0.0,
        final[0]["wh_fields"]     if final else 0,
    )
    return final