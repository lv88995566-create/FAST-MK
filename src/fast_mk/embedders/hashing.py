"""Zero-dependency multilingual feature-hashing embedder for offline tests & demos."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import re

from fast_mk.embedders.base import Embedder, Vector, l2_normalize


_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_CJK_RE = re.compile(r"^[\u4e00-\u9fff]+$")


def _extract_features(text: str) -> list[str]:
    """Extract Latin word tokens + CJK unigrams/bigrams for bilingual similarity."""
    features: list[str] = []
    for token in _TOKEN_RE.findall(text.lower()):
        if _CJK_RE.match(token):
            # Include both unigrams and bigrams so Traditional/Simplified Chinese phrases match well.
            for ch in token:
                features.append(f"c1:{ch}")
            for i in range(len(token) - 1):
                features.append(f"c2:{token[i : i + 2]}")
            if len(token) >= 3:
                for i in range(len(token) - 2):
                    features.append(f"c3:{token[i : i + 3]}")
        else:
            features.append(f"w:{token}")
            if len(token) >= 4:
                for i in range(len(token) - 2):
                    features.append(f"g3:{token[i : i + 3]}")
    return features


class HashingEmbedder(Embedder):
    """Deterministic, zero-dependency embedding provider using signed feature hashing.

    Intended for unit tests, CI, and instant local demos when large neural weights
    (Qwen3-Embedding / BGE-M3) are not downloaded yet.
    """

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions <= 0:
            raise ValueError("dimensions must be positive")
        self._dimensions = dimensions

    @property
    def model_name(self) -> str:
        return f"hashing-{self._dimensions}d"

    @property
    def dimension(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        results: list[Vector] = []
        for text in texts:
            vec = [0.0] * self._dimensions
            for feat in _extract_features(text):
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                val = int.from_bytes(digest, "little")
                bucket = val % self._dimensions
                sign = 1.0 if (val & 1) == 0 else -1.0
                weight = 1.5 if feat.startswith(("c2:", "w:")) else 1.0
                vec[bucket] += sign * weight
            results.append(l2_normalize(vec))
        return results
