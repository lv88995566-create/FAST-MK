"""Tests for DriveAuditReport, read-only GDriveCLIAdapter, and gdrive-audit CLI."""

from __future__ import annotations

from collections.abc import Sequence
import contextlib
import io
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from fast_mk import (
    DriveItem,
    GDriveCLIAdapter,
    audit_drive_items,
    format_audit_report,
)
from fast_mk.cli import main as cli_main


SAMPLE_GDRIVE_JSON = [
    {
        "id": "f1",
        "name": "節目錄音.mp3",
        "mimeType": "audio/mpeg",
        "size": "10485760",
        "modifiedTime": "2026-08-30T12:07:13Z",
    },
    {
        "id": "f2",
        "name": "節目錄音.mp3",
        "mimeType": "audio/mpeg",
        "size": "10485760",
        "modifiedTime": "2026-08-30T12:07:21Z",
    },
    {
        "id": "f3",
        "name": "節目錄音.mp3",
        "mimeType": "audio/mpeg",
        "size": "5242880",
        "modifiedTime": "2026-08-31T01:00:00Z",
    },
    {
        "id": "d1",
        "name": "光明之路素材",
        "mimeType": "application/vnd.google-apps.folder",
    },
    {
        "id": "d2",
        "name": "光明之路素材",
        "mimeType": "application/vnd.google-apps.folder",
    },
    {
        "id": "doc1",
        "name": "會議重點",
        "mimeType": "application/vnd.google-apps.document",
        "size": "2048",
    },
]


class GDriveAuditTest(unittest.TestCase):
    def test_audit_drive_items_detects_duplicates_versions_and_folders(self) -> None:
        items = [DriveItem.from_gdrive_json(x) for x in SAMPLE_GDRIVE_JSON]
        report = audit_drive_items(items)

        self.assertEqual(report.total_items, 6)
        self.assertEqual(report.file_count, 4)
        self.assertEqual(report.folder_count, 2)
        self.assertEqual(len(report.exact_duplicate_files), 1)
        self.assertEqual(report.extra_duplicate_file_count, 1)
        self.assertEqual(report.reclaimable_bytes, 10485760)
        self.assertEqual(len(report.same_name_different_size), 1)
        self.assertEqual(len(report.duplicate_folders), 1)
        self.assertEqual(report.extra_duplicate_folder_count, 1)

        serialized = report.to_dict()
        self.assertEqual(serialized["summary"]["extra_duplicate_files"], 1)
        summary_text = format_audit_report(report)
        self.assertIn("節目錄音.mp3", summary_text)
        self.assertIn("光明之路素材", summary_text)

    def test_gdrive_cli_adapter_is_strictly_readonly(self) -> None:
        commands: list[list[str]] = []

        def fake_runner(cmd: Sequence[str]) -> str:
            cmd_list = list(cmd)
            commands.append(cmd_list)
            if "ls" in cmd_list:
                return json.dumps(SAMPLE_GDRIVE_JSON)
            if "quota" in cmd_list:
                return "Used: 10 GB\nLimit: 100 GB"
            if "export" in cmd_list:
                out_file = Path(cmd_list[4])
                out_file.write_text("Google Docs 內容", encoding="utf-8")
                return ""
            if "download" in cmd_list:
                out_file = Path(cmd_list[cmd_list.index("--out") + 1])
                out_file.write_bytes(b"MP3BYTES")
                return ""
            return ""

        adapter = GDriveCLIAdapter(folder_id="root", max_items=50, runner=fake_runner)
        self.assertIn("Used: 10 GB", adapter.quota())

        report = adapter.audit()
        self.assertEqual(report.extra_duplicate_file_count, 1)
        self.assertEqual(len(list(adapter.scan())), 4)

        # Verify read_content uses export for Docs and download for binary files
        self.assertEqual(adapter.read_content("gdrive:doc1").decode("utf-8"), "Google Docs 內容")
        self.assertEqual(adapter.read_content("gdrive:f1"), b"MP3BYTES")

        # Verify every command invoked starts with `gdrive readonly`
        for cmd in commands:
            self.assertEqual(cmd[:2], ["gdrive", "readonly"])

        # Verify mutations are strictly blocked
        with self.assertRaises(PermissionError):
            adapter.move_file("gdrive:f1", "gdrive://f1/節目錄音.mp3", "target")
        with self.assertRaises(PermissionError):
            adapter._run_readonly("mutate", "trash", "f1")

    def test_cli_gdrive_audit_json(self) -> None:
        def fake_audit(self: GDriveCLIAdapter) -> object:
            return audit_drive_items([DriveItem.from_gdrive_json(x) for x in SAMPLE_GDRIVE_JSON])

        buf = io.StringIO()
        with patch.object(GDriveCLIAdapter, "audit", fake_audit):
            with contextlib.redirect_stdout(buf):
                code = cli_main(["gdrive-audit", "--max", "50", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["summary"]["exact_duplicate_file_groups"], 1)
        self.assertEqual(payload["summary"]["duplicate_folder_groups"], 1)


if __name__ == "__main__":
    unittest.main()
