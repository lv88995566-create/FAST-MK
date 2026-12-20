"""Configuration models and file loaders for FAST-MK."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import tomllib
from typing import Any


@dataclass(slots=True)
class EmbedderConfig:
    """Configuration for the embedding provider.

    Attributes:
        provider: One of ``"local"``, ``"api"``, or ``"hashing"``.
        model: Model preset (``"qwen3"``, ``"bge-m3"``) or full model identifier.
        device: Optional torch device string (e.g. ``"cpu"``, ``"cuda"``).
        dimensions: Optional output dimension (supported by Qwen3 MRL and HashingEmbedder).
        api_base_url: Base URL for OpenAI-compatible embedding endpoints (e.g. Ollama).
        api_key: Optional API key for remote OpenAI-compatible embedding endpoints.
        query_instruction: Optional instruction prefix for query embeddings.
    """

    provider: str = "local"
    model: str = "qwen3"
    device: str | None = None
    dimensions: int | None = None
    api_base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    query_instruction: str | None = None


@dataclass(slots=True)
class FastMKConfig:
    """Top-level configuration for a FAST-MK pipeline."""

    db_path: str = ".fast_mk/index.db"
    chunk_size: int = 500
    chunk_overlap: int = 80
    near_duplicate_threshold: float = 0.92
    archive_threshold: float = 0.55
    auto_archive_enabled: bool = False
    archive_base_dir: str | None = None
    embedder: EmbedderConfig = field(default_factory=EmbedderConfig)
    categories: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FastMKConfig:
        """Create a :class:`FastMKConfig` from a plain dictionary."""
        embedder_raw = data.get("embedder") or {}
        if not isinstance(embedder_raw, dict):
            raise ValueError("'embedder' section must be a mapping")

        embedder = EmbedderConfig(
            provider=str(embedder_raw.get("provider", "local")),
            model=str(embedder_raw.get("model", "qwen3")),
            device=embedder_raw.get("device"),
            dimensions=int(embedder_raw["dimensions"]) if embedder_raw.get("dimensions") is not None else None,
            api_base_url=str(embedder_raw.get("api_base_url", "http://localhost:11434/v1")),
            api_key=embedder_raw.get("api_key"),
            query_instruction=embedder_raw.get("query_instruction"),
        )

        categories_raw = data.get("categories") or {}
        if not isinstance(categories_raw, dict):
            raise ValueError("'categories' section must be a mapping of category -> description")
        categories = {str(k): str(v) for k, v in categories_raw.items()}

        return cls(
            db_path=str(data.get("db_path", ".fast_mk/index.db")),
            chunk_size=int(data.get("chunk_size", 500)),
            chunk_overlap=int(data.get("chunk_overlap", 80)),
            near_duplicate_threshold=float(data.get("near_duplicate_threshold", 0.92)),
            archive_threshold=float(data.get("archive_threshold", 0.55)),
            auto_archive_enabled=bool(data.get("auto_archive_enabled", False)),
            archive_base_dir=str(data["archive_base_dir"]) if data.get("archive_base_dir") else None,
            embedder=embedder,
            categories=categories,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> FastMKConfig:
        """Load configuration from a ``.toml``, ``.json``, or ``.yaml``/``.yml`` file."""
        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(f"Config file not found: {file_path}")

        suffix = file_path.suffix.lower()
        if suffix == ".toml":
            with file_path.open("rb") as fh:
                raw = tomllib.load(fh)
        elif suffix == ".json":
            with file_path.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "Loading YAML config requires PyYAML. Install it with: pip install 'fast-mk[yaml]'"
                ) from exc
            with file_path.open("r", encoding="utf-8") as fh:
                raw = yaml.safe_load(fh) or {}
        else:
            raise ValueError(f"Unsupported config format '{suffix}'. Use .toml, .json, or .yaml")

        if not isinstance(raw, dict):
            raise ValueError(f"Config file {file_path} must contain a top-level mapping")
        return cls.from_dict(raw)
