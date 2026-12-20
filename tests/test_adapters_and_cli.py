"""Tests for LocalFolderAdapter watcher, GoogleDriveAdapter, and CLI commands."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from fast_mk.adapters import GoogleDriveAdapter, LocalFolderAdapter
from fast_mk.cli import main as cli_main
from fast_mk.events import DriveEvent, EventType


class _MockExec:
    def __init__(self, result: object) -> None:
        self._result = result

    def execute(self) -> object:
        return self._result


class _MockFilesResource:
    def __init__(self) -> None:
        self.moved_calls: list[dict[str, object]] = []

    def list(self, **kwargs: object) -> _MockExec:
        return _MockExec(
            {
                "files": [
                    {
                        "id": "gd1",
                        "name": "Q1報告.gdoc",
                        "mimeType": "application/vnd.google-apps.document",
                        "modifiedTime": "2026-12-20T01:00:00Z",
                        "parents": ["folder_root"],
                    }
                ]
            }
        )

    def get(self, fileId: str, fields: str = "") -> _MockExec:
        return _MockExec(
            {
                "id": fileId,
                "name": "Q1報告.gdoc",
                "mimeType": "application/vnd.google-apps.document",
                "parents": ["folder_root"],
            }
        )

    def export(self, fileId: str, mimeType: str) -> _MockExec:
        return _MockExec("這是從 Google Docs 匯出的報告內容".encode("utf-8"))

    def update(self, **kwargs: object) -> _MockExec:
        self.moved_calls.append(kwargs)
        return _MockExec({"id": kwargs["fileId"], "parents": [kwargs["addParents"]]})


class _MockChangesResource:
    def getStartPageToken(self) -> _MockExec:
        return _MockExec({"startPageToken": "100"})

    def list(self, pageToken: str, fields: str = "") -> _MockExec:
        return _MockExec(
            {
                "newStartPageToken": "101",
                "changes": [
                    {
                        "fileId": "gd2",
                        "removed": False,
                        "file": {
                            "id": "gd2",
                            "name": "新增會議紀錄.txt",
                            "mimeType": "text/plain",
                            "size": "42",
                            "trashed": False,
                            "parents": ["folder_root"],
                        },
                    },
                    {
                        "fileId": "gd3",
                        "removed": True,
                    },
                ],
            }
        )


class _MockDriveService:
    def __init__(self) -> None:
        self._files = _MockFilesResource()
        self._changes = _MockChangesResource()

    def files(self) -> _MockFilesResource:
        return self._files

    def changes(self) -> _MockChangesResource:
        return self._changes


class AdaptersAndCliTest(unittest.TestCase):
    def test_local_folder_polling_watcher_detects_create_modify_delete(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = LocalFolderAdapter(root, poll_interval=0.05, prefer_watchdog=False)
            received: list[DriveEvent] = []
            stop = threading.Event()

            worker = threading.Thread(
                target=adapter.watch,
                kwargs={"on_event": received.append, "stop_event": stop},
                daemon=True,
            )
            worker.start()

            time.sleep(0.1)
            f = root / "hello.txt"
            f.write_text("第一版內容", encoding="utf-8")
            time.sleep(0.15)
            f.write_text("第二版更新內容，變更檔案大小", encoding="utf-8")
            time.sleep(0.15)
            f.unlink()
            time.sleep(0.15)

            stop.set()
            worker.join(timeout=2.0)

            types = [e.event_type for e in received]
            self.assertIn(EventType.CREATED, types)
            self.assertIn(EventType.MODIFIED, types)
            self.assertIn(EventType.DELETED, types)

    def test_google_drive_adapter_scan_poll_read_move_webhook(self) -> None:
        service = _MockDriveService()
        adapter = GoogleDriveAdapter(service=service, folder_id="folder_root")

        scanned = list(adapter.scan())
        self.assertEqual(len(scanned), 1)
        self.assertEqual(scanned[0].file_id, "gdrive:gd1")

        # Export Google Doc content
        content = adapter.read_content("gdrive:gd1")
        self.assertIn("Google Docs", content.decode("utf-8"))

        # Prime token then poll incremental changes
        self.assertEqual(adapter.poll_changes_once(), [])
        self.assertEqual(adapter.page_token, "100")

        changes = adapter.poll_changes_once()
        self.assertEqual(adapter.page_token, "101")
        self.assertEqual([c.event_type for c in changes], [EventType.MODIFIED, EventType.DELETED])

        # Move file
        new_path = adapter.move_file("gdrive:gd1", scanned[0].path, "target_folder_id")
        self.assertIn("gd1", new_path)
        self.assertEqual(service._files.moved_calls[0]["addParents"], "target_folder_id")

        # Webhook header parser
        parsed = GoogleDriveAdapter.parse_webhook_headers(
            {
                "X-Goog-Channel-ID": "ch-1",
                "X-Goog-Resource-State": "update",
                "X-Goog-Resource-ID": "res-9",
                "X-Goog-Message-Number": "42",
            }
        )
        self.assertEqual(parsed["resource_state"], "update")
        self.assertEqual(parsed["channel_id"], "ch-1")

    def test_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            docs = Path(tmp) / "docs"
            docs.mkdir()
            (docs / "a.txt").write_text("系統架構與部署指南說明", encoding="utf-8")
            (docs / "b.txt").write_text("系統架構與部署指南說明", encoding="utf-8")
            db = str(Path(tmp) / "cli.db")

            def _run(argv: list[str]) -> str:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    code = cli_main(argv)
                self.assertEqual(code, 0)
                return buf.getvalue()

            scan_out = json.loads(_run(["--db", db, "--provider", "hashing", "scan", str(docs), "--json"]))
            self.assertEqual(len(scan_out), 2)

            search_out = json.loads(_run(["--db", db, "--provider", "hashing", "search", "部署指南", "--json"]))
            self.assertGreaterEqual(len(search_out), 1)

            dedup_out = json.loads(_run(["--db", db, "--provider", "hashing", "dedup", "--json"]))
            self.assertEqual(len(dedup_out), 1)
            self.assertEqual(dedup_out[0]["kind"], "exact")

            stats_out = json.loads(_run(["--db", db, "--provider", "hashing", "stats", "--json"]))
            self.assertEqual(stats_out["documents"], 2)


if __name__ == "__main__":
    unittest.main()
