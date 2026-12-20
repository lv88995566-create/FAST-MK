"""Base embedding provider contract and pure-Python vector math helpers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import math


Vector = list[float]


def l2_normalize(vec: Sequence[float]) -> Vector:
    """Return an L2-normalized copy of ``vec`` (or zeros if norm is 0)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return [0.0 for _ in vec]
    return [float(x / norm) for x in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(a) != len(b):
        raise ValueError(f"Vector dimension mismatch: {len(a)} != {len(b)}")
    if not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def mean_pool(vectors: Sequence[Sequence[float]]) -> Vector:
    """Average a non-empty list of equal-length vectors and L2-normalize the result."""
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"Vector dimension mismatch in mean_pool: {len(vec)} != {dim}")
        for i, val in enumerate(vec):
            acc[i] += val
    count = float(len(vectors))
    return l2_normalize([v / count for v in acc])


class Embedder(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable model identifier."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Output vector dimension."""

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        """Embed one or more document chunks into L2-normalized vectors."""

    def embed_query(self, query: str) -> Vector:
        """Embed a single search query. Override for instruction-aware models."""
        results = self.embed_documents([query])
        return results[0] if results else []
