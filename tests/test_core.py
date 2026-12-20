"""Tests for config loading, event bus, extractors, chunking, and embedder presets."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from fast_mk.chunking import chunk_text
from fast_mk.config import EmbedderConfig, FastMKConfig
from fast_mk.embedders import HashingEmbedder, create_embedder, resolve_model_id
from fast_mk.events import DriveEvent, EventBus, EventType
from fast_mk.extractors import compute_sha256_bytes, extract_text_from_bytes


class CoreModulesTest(unittest.TestCase):
    def test_load_example_toml_config(self) -> None:
        example = Path(__file__).resolve().parents[1] / "config.example.toml"
        cfg = FastMKConfig.from_file(example)
        self.assertEqual(cfg.embedder.provider, "local")
        self.assertEqual(cfg.embedder.model, "qwen3")
        self.assertIn("財務與發票", cfg.categories)
        self.assertAlmostEqual(cfg.near_duplicate_threshold, 0.92)

    def test_load_json_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            p.write_text(
                json.dumps(
                    {
                        "db_path": ":memory:",
                        "embedder": {"provider": "hashing", "dimensions": 128},
                        "categories": {"技術": "程式與架構"},
                    }
                ),
                encoding="utf-8",
            )
            cfg = FastMKConfig.from_file(p)
            self.assertEqual(cfg.db_path, ":memory:")
            embedder = create_embedder(cfg.embedder)
            self.assertIsInstance(embedder, HashingEmbedder)
            self.assertEqual(embedder.dimension, 128)

    def test_model_presets_switch_between_qwen3_and_bge_m3(self) -> None:
        self.assertEqual(resolve_model_id("qwen3"), "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(resolve_model_id("bge-m3"), "BAAI/bge-m3")
        self.assertEqual(resolve_model_id("custom/my-model"), "custom/my-model")

        local_qwen = create_embedder(EmbedderConfig(provider="local", model="qwen3"))
        local_bge = create_embedder(EmbedderConfig(provider="local", model="bge-m3"))
        self.assertEqual(local_qwen.model_name, "Qwen/Qwen3-Embedding-0.6B")
        self.assertEqual(local_bge.model_name, "BAAI/bge-m3")

    def test_event_bus_dispatch(self) -> None:
        bus = EventBus()
        seen: list[str] = []
        bus.subscribe(lambda e: seen.append(f"created:{e.file_id}"), EventType.CREATED)
        bus.subscribe(lambda e: seen.append(f"all:{e.file_id}"))

        ev = DriveEvent(event_type=EventType.CREATED, file_id="f1", path="/tmp/a.txt")
        bus.publish(ev)
        self.assertEqual(seen, ["created:f1", "all:f1"])

    def test_extractor_and_sha256(self) -> None:
        raw = "雲端硬碟事件處理測試".encode("utf-8")
        self.assertEqual(extract_text_from_bytes(raw, "note.txt"), "雲端硬碟事件處理測試")
        self.assertEqual(len(compute_sha256_bytes(raw)), 64)
        # Unsupported binary should return empty string rather than raising
        self.assertEqual(extract_text_from_bytes(b"\x89PNG\r\n\x1a\n", "photo.png"), "")

    def test_cjk_chunking_with_overlap(self) -> None:
        text = "。".join(f"這是第{i}段關於雲端硬碟索引與自動歸檔的說明文字" for i in range(25)) + "。"
        chunks = chunk_text(text, chunk_size=120, chunk_overlap=25)
        self.assertGreater(len(chunks), 2)
        for idx, chunk in enumerate(chunks):
            self.assertEqual(chunk.index, idx)
            self.assertTrue(chunk.text)
            self.assertLessEqual(len(chunk.text), 120)


if __name__ == "__main__":
    unittest.main()
