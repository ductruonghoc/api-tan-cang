"""
engine/faiss_store.py
Manages a FAISS IndexFlatIP (inner-product / cosine similarity, after L2-norm)
index with a persistent JSON ID-map that bridges FAISS integer IDs ↔ SQLite
media_chunks.id.

Layout on disk
--------------
  faiss_store/index.faiss    – the FAISS index binary
  faiss_store/id_map.json    – {"faiss_id": chunk_id, ...}  (string keys)

The FAISS index uses IndexIDMap2 so we can add vectors with explicit IDs
and later search by those IDs.  We use media_chunks.id directly as the FAISS ID
(both are integers), which eliminates the need for a separate mapping layer
but we keep the JSON file as a convenient audit log.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from core.logging_config import logger


class FAISSStore:
    """
    Thread-safe wrapper around a FAISS IndexIDMap2(IndexFlatIP) index.

    Why IndexFlatIP?
    ----------------
    We L2-normalise all embeddings before storing them, so inner product
    is equivalent to cosine similarity.  Flat search guarantees exact
    nearest-neighbour results (no approximate ANN error).
    """

    def __init__(self, index_path: Path, id_map_path: Path, dim: int = 768) -> None:
        self.index_path = Path(index_path)
        self.id_map_path = Path(id_map_path)
        self.dim = dim
        self._lock = threading.Lock()
        self._index = None
        self._id_map: dict[int, int] = {}   # faiss_id → chunk_id (same here)
        self._load_or_create()

    # ── init ──────────────────────────────────────────────────────────────────

    def _load_or_create(self) -> None:
        try:
            import faiss
        except ImportError:
            raise ImportError("faiss-cpu not installed. Run: pip install faiss-cpu")

        if self.index_path.exists():
            logger.info("Loading FAISS index from {}", self.index_path)
            self._index = faiss.read_index(str(self.index_path))
            if self.id_map_path.exists():
                data = json.loads(self.id_map_path.read_text())
                self._id_map = {int(k): int(v) for k, v in data.items()}
            logger.info(
                "FAISS index loaded: {} vectors, dim={}",
                self._index.ntotal,
                self.dim,
            )
        else:
            logger.info("Creating new FAISS IndexIDMap2(IndexFlatIP) dim={}", self.dim)
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            flat = faiss.IndexFlatIP(self.dim)
            self._index = faiss.IndexIDMap2(flat)

    # ── write ─────────────────────────────────────────────────────────────────

    def add(self, chunk_ids: list[int], vectors: np.ndarray) -> None:
        """
        Add vectors to the index.

        Args:
            chunk_ids: media_chunks.id for each vector (used as FAISS IDs).
            vectors:   Float32 array of shape (N, dim), already L2-normalised.
        """
        if len(chunk_ids) == 0:
            return

        assert vectors.ndim == 2, "vectors must be 2-D"
        assert vectors.shape[0] == len(chunk_ids), "chunk_ids and vectors must match"
        assert vectors.dtype == np.float32

        ids_np = np.array(chunk_ids, dtype=np.int64)

        with self._lock:
            self._index.add_with_ids(vectors, ids_np)
            for cid in chunk_ids:
                self._id_map[cid] = cid          # identity mapping (kept for audit)
            self._persist()

        logger.debug("FAISS: added {} vectors (total={})", len(chunk_ids), self._index.ntotal)

    def remove(self, chunk_ids: list[int]) -> None:
        """Remove vectors by their chunk_id / FAISS ID."""
        if not chunk_ids:
            return
        import faiss
        sel = faiss.IDSelectorArray(np.array(chunk_ids, dtype=np.int64))
        with self._lock:
            self._index.remove_ids(sel)
            for cid in chunk_ids:
                self._id_map.pop(cid, None)
            self._persist()
        logger.debug("FAISS: removed {} vectors", len(chunk_ids))

    # ── search ────────────────────────────────────────────────────────────────

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 10,
        category_ids: Optional[list[int]] = None,
    ) -> list[tuple[int, float]]:
        """
        Nearest-neighbour search.

        Args:
            query_vector:  Shape (dim,) float32, L2-normalised.
            top_k:         Number of results.
            category_ids:  If provided, post-filter results to these categories.
                           (Pre-filtering in FAISS Flat requires an IDSelector;
                            we do post-filter here for simplicity.)

        Returns:
            List of (chunk_id, score) sorted by score descending.
        """
        if self._index.ntotal == 0:
            return []

        q = query_vector.reshape(1, -1).astype(np.float32)
        # Fetch more results if we need to post-filter
        k = min(top_k * 5 if category_ids else top_k, self._index.ntotal)

        with self._lock:
            scores, ids = self._index.search(q, k)

        results: list[tuple[int, float]] = []
        for score, fid in zip(scores[0], ids[0]):
            if fid == -1:
                continue
            results.append((int(fid), float(score)))

        # Post-filter by category is handled in the retriever (needs DB join)
        return results[:top_k]

    # Search by allowed IDs (used for confirming mode, where we only want to
    def search_by_ids(
    self,
    query_vector: np.ndarray,
    allowed_ids: list[int],
    top_k: int = 10,
) -> list[tuple[int, float]]:
        """
        Search and keep only results whose FAISS IDs are in allowed_ids.
        """
        if self._index.ntotal == 0 or top_k <= 0 or not allowed_ids:
            return []

        allowed_set = set(int(x) for x in allowed_ids)
        q = query_vector.reshape(1, -1).astype(np.float32)

        # Progressive widening so filtering does not starve results when
        # allowed_ids is sparse within the full index.
        k = min(max(top_k * 8, top_k), self._index.ntotal)

        while True:
            with self._lock:
                scores, ids = self._index.search(q, k)

            results: list[tuple[int, float]] = []
            for score, fid in zip(scores[0], ids[0]):
                if fid == -1:
                    continue
                fid_i = int(fid)
                if fid_i in allowed_set:
                    results.append((fid_i, float(score)))
                    if len(results) >= top_k:
                        return results

            if k >= self._index.ntotal:
                return results

            k = min(self._index.ntotal, k * 2)

    # ── reconstruct ───────────────────────────────────────────────────────────

    def reconstruct(self, vector_id: int) -> "np.ndarray | None":
        """
        Retrieve the stored float32 vector for a single ID.
        Returns None if the ID is not present or reconstruction fails.
        IndexIDMap2(IndexFlatIP) fully supports reconstruction.
        """
        try:
            vec = np.zeros((self.dim,), dtype=np.float32)
            with self._lock:
                self._index.reconstruct(vector_id, vec)
            return vec
        except Exception:
            return None

    def reconstruct_batch(self, vector_ids: list[int]) -> "dict[int, np.ndarray]":
        """
        Retrieve stored float32 vectors for a list of IDs.
        Returns {id: vector} for IDs that were found; missing IDs are omitted.
        """
        if not vector_ids:
            return {}
        result: dict[int, np.ndarray] = {}
        for vid in vector_ids:
            v = self.reconstruct(vid)
            if v is not None:
                result[vid] = v
        return result

    # ── persistence ───────────────────────────────────────────────────────────

    def _persist(self) -> None:
        """Save index and ID map to disk. Must be called under self._lock."""
        import faiss
        faiss.write_index(self._index, str(self.index_path))
        self.id_map_path.write_text(
            json.dumps({str(k): v for k, v in self._id_map.items()}, indent=2)
        )

    def save(self) -> None:
        """Public method to force a save (e.g. during graceful shutdown)."""
        with self._lock:
            self._persist()

    # ── info ──────────────────────────────────────────────────────────────────

    @property
    def total_vectors(self) -> int:
        return self._index.ntotal if self._index else 0


# ── Singleton ────────────────────────────────────────────────────────────────

_stores: dict[str, FAISSStore] = {}

def get_faiss_store(index_name: str = "index") -> FAISSStore:
    """Quản lý nhiều FAISS store dựa trên cấu trúc path trong settings."""
    global _stores
    if index_name not in _stores:
        from core.config import get_settings
        s = get_settings()
        
        # Parse đường dẫn gốc từ settings
        original_idx_path = Path(s.FAISS_INDEX_PATH)
        original_map_path = Path(s.FAISS_MAPPING_PATH)
        
        # Tạo tên file mới dựa trên index_name (ví dụ: index_summary.faiss)
        new_idx_name = f"{index_name}{original_idx_path.suffix}"
        new_map_name = f"{index_name}{original_map_path.suffix}"
        
        # Đường dẫn đầy đủ đến file mới
        final_idx_path = original_idx_path.parent / new_idx_name
        final_map_path = original_map_path.parent / new_map_name
        
        # Đảm bảo thư mục ./faiss_store tồn tại
        final_idx_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initializing FAISS store [{index_name}] at {final_idx_path}")
        
        _stores[index_name] = FAISSStore(
            index_path=str(final_idx_path),
            id_map_path=str(final_map_path),
            dim=s.EMBEDDING_DIM,
        )
    return _stores[index_name]