"""Local Sentence-Transformers embedder supporting Qwen3-Embedding and BGE-M3."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fast_mk.embedders.base import Embedder, Vector, l2_normalize


MODEL_PRESETS: dict[str, str] = {
    "qwen3": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
    "qwen3-4b": "Qwen/Qwen3-Embedding-4B",
    "qwen3-8b": "Qwen/Qwen3-Embedding-8B",
    "bge-m3": "BAAI/bge-m3",
}

DEFAULT_QWEN_QUERY_INSTRUCTION = (
    "Instruct: Given a user query, retrieve relevant file passages from the cloud drive\nQuery: "
)


def resolve_model_id(model: str) -> str:
    """Resolve short presets like ``'qwen3'`` or ``'bge-m3'`` to Hugging Face IDs."""
    return MODEL_PRESETS.get(model.strip().lower(), model)


class SentenceTransformerEmbedder(Embedder):
    """Run open-weight embedding models locally via ``sentence-transformers``.

    Supports switching between ``Qwen/Qwen3-Embedding-0.6B`` (preset ``"qwen3"``)
    and ``BAAI/bge-m3`` (preset ``"bge-m3"``) with a single configuration line.
    Weights are loaded lazily on first embedding call.
    """

    def __init__(
        self,
        model: str = "qwen3",
        device: str | None = None,
        dimensions: int | None = None,
        query_instruction: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self._model_id = resolve_model_id(model)
        self._device = device
        self._dimensions = dimensions
        self._batch_size = batch_size
        self._model: Any | None = None
        if query_instruction is not None:
            self._query_instruction = query_instruction
        elif "qwen3-embedding" in self._model_id.lower():
            self._query_instruction = DEFAULT_QWEN_QUERY_INSTRUCTION
        else:
            self._query_instruction = ""

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Local embedding models require 'sentence-transformers'. "
                "Install with: pip install 'fast-mk[local]'"
            ) from exc

        kwargs: dict[str, Any] = {}
        if self._device:
            kwargs["device"] = self._device
        if self._dimensions is not None:
            kwargs["truncate_dim"] = self._dimensions
        self._model = SentenceTransformer(self._model_id, **kwargs)
        return self._model

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def dimension(self) -> int:
        if self._dimensions is not None:
            return self._dimensions
        model = self._ensure_loaded()
        dim = model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {self._model_id}")
        return int(dim)

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []
        model = self._ensure_loaded()
        vectors = model.encode(
            list(texts),
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [l2_normalize([float(x) for x in row]) for row in vectors]

    def embed_query(self, query: str) -> Vector:
        formatted = f"{self._query_instruction}{query}" if self._query_instruction else query
        return self.embed_documents([formatted])[0]
