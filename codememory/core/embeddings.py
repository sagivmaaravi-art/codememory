"""Embedding backends.

Default is a deterministic feature-hashing embedder (numpy only) so the whole
library works offline with zero model downloads. Install the
``codememory[embeddings]`` extra to switch to sentence-transformers
(all-MiniLM-L6-v2) — same interface, drop-in via config.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from typing import Protocol

import numpy as np

from ..utils.config import EmbeddingConfig
from ..utils.helpers import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Signed feature hashing over identifier-aware tokens + bigrams.

    Not semantic in the neural sense, but strong for code search where the
    vocabulary (identifiers, tech names, decision keywords) carries the
    signal — and it is fully deterministic and dependency-free.
    """
    name = "hashing"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _bucket(self, token: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=8).digest(), "big")
        return h % self.dim, 1.0 if (h >> 17) & 1 else -1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            toks = list(tokenize(text))
            counts: Counter[str] = Counter(toks)
            counts.update(f"{a}_{b}" for a, b in zip(toks, toks[1:]))
            vec = out[row]
            for tok, c in counts.items():
                idx, sign = self._bucket(tok)
                vec[idx] += sign * (1.0 + math.log(c))
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
        return out


class SentenceTransformerEmbedder:  # pragma: no cover - optional extra
    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # type: ignore
        self._model = SentenceTransformer(model)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)


def get_embedder(cfg: EmbeddingConfig) -> Embedder:
    if cfg.backend == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(cfg.model)
        except Exception:  # missing extra / offline — degrade gracefully
            pass
    return HashingEmbedder(cfg.dim)
