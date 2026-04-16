"""
engine/cache.py
Redis semantic cache.

For every query we store:
  Key   : "rag:cache:<query_hash>"
  Value : JSON {"query": str, "answer": str, "sources": [...], "vector": [float, ...]}

On a new query:
  1. Compute query embedding.
  2. Scan existing cache keys and compute cosine similarity.
  3. If similarity > threshold → cache hit, return stored answer.
  4. Otherwise → cache miss, proceed with full RAG pipeline.

This is a simple linear-scan cache.  For production with >10k cached entries,
consider Redis Stack (RedisSearch with vector index) for O(log N) lookups.
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np

from core.config import get_settings
from core.logging_config import logger


class SemanticCache:
    """Async Redis semantic cache backed by cosine similarity."""

    def __init__(self) -> None:
        self._redis = None
        self._enabled = False

    async def connect(self) -> None:
        s = get_settings()
        if not s.REDIS_ENABLED:
            logger.info("Redis cache disabled (REDIS_ENABLED=false)")
            return
        try:
            import redis.asyncio as aioredis
            self._redis = await aioredis.from_url(
                s.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
            )
            await self._redis.ping()
            self._enabled = True
            logger.info("Redis cache connected: {}", s.REDIS_URL)
        except Exception as e:
            logger.warning(
                "Redis cache unavailable ({}). Continuing without cache.", e
            )
            self._enabled = False

    async def close(self) -> None:
        if self._redis:
            await self._redis.aclose()

    # ── public API ────────────────────────────────────────────────────────────

    async def lookup(
        self,
        query_vector: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Optional[dict]:
        """
        Look up a cached answer by semantic similarity.

        Returns the cached entry dict (keys: query, answer, sources) if found,
        otherwise None.
        """
        if not self._enabled:
            return None

        s = get_settings()
        threshold = threshold or s.CACHE_SIMILARITY_THRESHOLD

        try:
            keys = await self._redis.keys("rag:cache:*")
            if not keys:
                return None

            best_score = -1.0
            best_entry = None

            for key in keys:
                raw = await self._redis.get(key)
                if not raw:
                    continue
                entry = json.loads(raw)
                cached_vec = np.array(entry["vector"], dtype=np.float32)
                score = float(np.dot(query_vector, cached_vec))  # cosine (both normalised)
                if score > best_score:
                    best_score = score
                    best_entry = entry

            if best_score >= threshold:
                logger.info(
                    "Cache HIT  (similarity={:.4f} >= {:.2f})", best_score, threshold
                )
                return best_entry

            logger.debug("Cache MISS (best_similarity={:.4f})", best_score)
            return None

        except Exception as e:
            logger.warning("Cache lookup error: {}", e)
            return None

    async def store(
        self,
        query: str,
        query_vector: np.ndarray,
        answer: str,
        sources: list[dict],
    ) -> None:
        """Store a query/answer pair in the cache."""
        if not self._enabled:
            return

        s = get_settings()
        import hashlib
        key = "rag:cache:" + hashlib.sha256(query.encode()).hexdigest()[:16]
        entry = {
            "query": query,
            "answer": answer,
            "sources": sources,
            "vector": query_vector.tolist(),
        }
        try:
            await self._redis.setex(key, s.REDIS_TTL_SECONDS, json.dumps(entry))
            logger.debug("Cache stored key={}", key)
        except Exception as e:
            logger.warning("Cache store error: {}", e)


# ── Singleton ─────────────────────────────────────────────────────────────────

_cache: Optional[SemanticCache] = None


def get_cache() -> SemanticCache:
    global _cache
    if _cache is None:
        _cache = SemanticCache()
    return _cache
