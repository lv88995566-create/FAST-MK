"""Integration tests for deduplication, semantic search, auto-archiving, and pipeline events."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fast_mk import (
    DriveEvent,
    EmbedderConfig,
    EventType,
    FastMKConfig,
    FastMKPipeline,
    LocalFolderAdapter,
)


class RagPipelineTest(unittest.TestCase):
    def _make_config(self, db_path: str, archive_dir: str | None = None) -> FastMKConfig:
        return FastMKConfig(
            db_path=db_path,
            near_duplicate_threshold=0.80,
            archive_threshold=0.10,
            auto_archive_enabled=False,
            archive_base_dir=archive_dir,
            embedder=EmbedderConfig(provider="hashing", dimensions=384),
            categories={
                "財務與發票": "發票 報帳 收據 預算表 會計 對帳單 款項明細 財務報表",
                "會議紀錄": "會議紀錄 週會 議程 待辦事項 討論重點 專案進度 決議",
                "技術文件": "系統架構 API 規格 程式設計 部署指南 資料庫設計 除錯報告",
            },
        )

    def test_dedup_search_archive_and_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs_dir = Path(tmp) / "docs"
            archive_dir = Path(tmp) / "archived"
            docs_dir.mkdir()
            db_path = str(Path(tmp) / "index.db")

            invoice = docs_dir / "invoice_q1.txt"
            invoice.write_text(
                "2026 第一季財務報表與發票報帳明細：供應商款項對帳單與收據彙整。",
                encoding="utf-8",
            )
            invoice_exact_copy = docs_dir / "invoice_q1_copy.txt"
            invoice_exact_copy.write_text(invoice.read_text(encoding="utf-8"), encoding="utf-8")

            invoice_near_copy = docs_dir / "invoice_q1_v2.txt"
            invoice_near_copy.write_text(
                "2026 第一季財務報表與發票報帳明細：供應商款項對帳單與收據彙整（修訂版）。",
                encoding="utf-8",
            )

            meeting = docs_dir / "weekly_meeting.md"
            meeting.write_text(
                "本週專案週會會議紀錄與議程：確認待辦事項、討論重點與下週專案進度決議。",
                encoding="utf-8",
            )

            tech = docs_dir / "architecture.md"
            tech.write_text(
                "系統架構與 API 規格設計文件：說明資料庫設計、部署指南與程式設計原則。",
                encoding="utf-8",
            )

            cfg = self._make_config(db_path=db_path, archive_dir=str(archive_dir))
            with FastMKPipeline(config=cfg) as pipeline:
                adapter = LocalFolderAdapter(docs_dir)
                results = pipeline.scan_adapter(adapter)
                self.assertEqual(len(results), 5)
                self.assertEqual(pipeline.store.stats()["documents"], 5)

                # 1. Semantic search returns the right document at rank 1
                meeting_hits = pipeline.search("週會討論重點與待辦事項決議", top_k=3)
                self.assertTrue(meeting_hits)
                self.assertTrue(meeting_hits[0].path.endswith("weekly_meeting.md"))

                tech_hits = pipeline.search("API 規格與資料庫設計部署指南", top_k=3)
                self.assertTrue(tech_hits)
                self.assertTrue(tech_hits[0].path.endswith("architecture.md"))

                # 2. Dedup finds both exact SHA-256 copy and near-duplicate revision
                dups = pipeline.find_duplicates()
                kinds = {d.kind for d in dups}
                self.assertIn("exact", kinds)
                self.assertIn("near", kinds)

                # 3. Auto-archive classifies and safely moves file when dry_run=False
                tech_doc = pipeline.store.get_document_by_path(str(tech.resolve()))
                self.assertIsNotNone(tech_doc)
                assert tech_doc is not None

                preview = pipeline.apply_archive(tech_doc.file_id, dry_run=True)
                self.assertTrue(preview.should_archive)
                self.assertEqual(preview.category, "技術文件")
                self.assertFalse(preview.moved)
                self.assertTrue(tech.exists())

                applied = pipeline.apply_archive(tech_doc.file_id, dry_run=False)
                self.assertTrue(applied.moved)
                self.assertIsNotNone(applied.destination_path)
                assert applied.destination_path is not None
                self.assertTrue(Path(applied.destination_path).exists())
                self.assertFalse(tech.exists())

                # 4. Deletion event removes document & chunks from store
                del_res = pipeline.process_event(
                    DriveEvent(
                        event_type=EventType.DELETED,
                        file_id=tech_doc.file_id,
                        path=applied.destination_path,
                    )
                )
                self.assertTrue(del_res.deleted)
                self.assertIsNone(pipeline.store.get_document(tech_doc.file_id))
                self.assertEqual(pipeline.store.stats()["documents"], 4)


if __name__ == "__main__":
    unittest.main()
