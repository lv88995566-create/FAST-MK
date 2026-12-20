"""Embedding provider exports and configuration factory."""

from __future__ import annotations

from fast_mk.config import EmbedderConfig
from fast_mk.embedders.api import OpenAICompatibleEmbedder
from fast_mk.embedders.base import Embedder, Vector, cosine_similarity, l2_normalize, mean_pool
from fast_mk.embedders.hashing import HashingEmbedder
from fast_mk.embedders.local import MODEL_PRESETS, SentenceTransformerEmbedder, resolve_model_id


def create_embedder(config: EmbedderConfig) -> Embedder:
    """Instantiate an :class:`Embedder` from an :class:`EmbedderConfig`."""
    provider = config.provider.strip().lower()
    if provider == "local":
        return SentenceTransformerEmbedder(
            model=config.model,
            device=config.device,
            dimensions=config.dimensions,
            query_instruction=config.query_instruction,
        )
    if provider in {"api", "ollama", "openai"}:
        return OpenAICompatibleEmbedder(
            model=config.model,
            api_base_url=config.api_base_url,
            api_key=config.api_key,
            dimensions=config.dimensions,
        )
    if provider in {"hashing", "offline", "test"}:
        return HashingEmbedder(dimensions=config.dimensions or 384)
    raise ValueError(
        f"Unknown embedder provider '{config.provider}'. Use 'local', 'api', or 'hashing'."
    )


__all__ = [
    "Embedder",
    "HashingEmbedder",
    "MODEL_PRESETS",
    "OpenAICompatibleEmbedder",
    "SentenceTransformerEmbedder",
    "Vector",
    "cosine_similarity",
    "create_embedder",
    "l2_normalize",
    "mean_pool",
    "resolve_model_id",
]
