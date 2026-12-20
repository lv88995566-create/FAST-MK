"""OpenAI-compatible HTTP embedder (Ollama, vLLM, SiliconFlow, OpenAI, etc.)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import os
import urllib.error
import urllib.request

from fast_mk.embedders.base import Embedder, Vector, l2_normalize


class OpenAICompatibleEmbedder(Embedder):
    """Call any OpenAI-compatible ``/embeddings`` HTTP endpoint using stdlib urllib.

    Works out of the box with local Ollama (``http://localhost:11434/v1`` with
    ``qwen3-embedding:0.6b`` or ``bge-m3``) as well as hosted inference APIs.
    """

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        api_base_url: str = "http://localhost:11434/v1",
        api_key: str | None = None,
        dimensions: int | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._model = model
        self._endpoint = f"{api_base_url.rstrip('/')}/embeddings"
        self._api_key = api_key or os.environ.get("FAST_MK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self._dimensions = dimensions
        self._timeout = timeout
        self._observed_dim: int | None = dimensions

    @property
    def model_name(self) -> str:
        return self._model

    @property
    def dimension(self) -> int:
        if self._observed_dim is None:
            sample = self.embed_documents(["dimension probe"])
            self._observed_dim = len(sample[0]) if sample else 0
        return self._observed_dim

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        if not texts:
            return []

        payload: dict[str, object] = {
            "model": self._model,
            "input": list(texts),
        }
        if self._dimensions is not None:
            payload["dimensions"] = self._dimensions

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        req = urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Embedding API HTTP {exc.code} at {self._endpoint}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Could not reach embedding API at {self._endpoint}: {exc.reason}") from exc

        items = sorted(body.get("data", []), key=lambda item: item.get("index", 0))
        vectors = [l2_normalize([float(x) for x in item["embedding"]]) for item in items]
        if vectors and self._observed_dim is None:
            self._observed_dim = len(vectors[0])
        return vectors
