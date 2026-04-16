"""
engine/embedder.py
Wraps sentence-transformers to produce dense embeddings for Vietnamese text.

Primary model : dangvantuan/vietnamese-embedding  (768-dim, 512 token limit)
Fallback       : intfloat/multilingual-e5-base    (768-dim, 512 token limit)

Usage
-----
    embedder = get_embedder()
    vectors = embedder.encode(["câu hỏi 1", "câu hỏi 2"])   # (N, 768) float32
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np

from core.config import get_settings
from core.logging_config import logger


class Embedder:
    """Thin wrapper around SentenceTransformer with batching + normalisation."""

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size

        logger.info("Loading embedding model: {} on {}", model_name, device)
        try:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name, device=device)
            self._model.max_seq_length = max_length
            # Ensure the tokenizer knows to truncate
            self._model.max_seq_length = self.max_length 
            self._model.tokenizer.model_max_length = self.max_length 
        except Exception as e:
            logger.error("Failed to load embedding model: {}", e)
            raise

        # Warm up
        _ = self._model.encode(["warmup"], show_progress_bar=False)
        logger.info("Embedding model loaded. Dim={}", self.dim)

    @property
    def dim(self) -> int:
        return self._model.get_sentence_embedding_dimension()  # type: ignore[return-value]

    def encode(
        self,
        texts: Sequence[str],
        normalize: bool = True,
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        Encode texts into float32 vectors of shape (N, dim).

        Args:
            texts:         List of input strings.
            normalize:     L2-normalise (enables cosine similarity via dot product).
            show_progress: Show tqdm progress bar for large batches.

        Returns:
            numpy array shape (len(texts), dim) dtype float32.
        """
        if not texts:
            return np.empty((0, self.dim), dtype=np.float32)
        
        texts = [str(t)[:self.max_length * 2].lower() for t in texts]
        
        vectors = self._model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=normalize,
            convert_to_numpy=True,
        )
        return vectors.astype(np.float32)

    def encode_single(self, text: str, normalize: bool = True) -> np.ndarray:
        """Convenience wrapper for a single string → shape (dim,)."""
        return self.encode([text], normalize=normalize)[0]


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """Singleton embedder, loaded once at first call."""
    s = get_settings()
    return Embedder(
        model_name=s.EMBEDDING_MODEL,
        device=s.EMBEDDING_DEVICE,
        max_length=s.EMBEDDING_MAX_LENGTH,
    )
