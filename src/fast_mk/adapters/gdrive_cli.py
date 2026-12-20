"""Strictly read-only Google Drive adapter powered by the ``gdrive`` CLI."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

from fast_mk.adapters.base import DriveAdapter
from fast_mk.audit import DriveAuditReport, DriveItem, audit_drive_items
from fast_mk.events import DriveEvent, EventType


EXPORT_FORMATS: dict[str, str] = {
    "application/vnd.google-apps.document": "txt",
    "application/vnd.google-apps.spreadsheet": "csv",
    "application/vnd.google-apps.presentation": "txt",
}

CommandRunner = Callable[[Sequence[str]], str]


def _default_runner(cmd: Sequence[str]) -> str:
    proc = subprocess.run(
        list(cmd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Command {' '.join(cmd)} failed (exit {proc.returncode}): {detail}")
    return proc.stdout


class GDriveCLIAdapter(DriveAdapter):
    """Read-only Google Drive adapter that delegates exclusively to ``gdrive readonly``.

    Safety guarantee: this adapter NEVER invokes ``gdrive mutate`` commands and
    explicitly rejects :meth:`move_file`.
    """

    def __init__(
        self,
        folder_id: str | None = None,
        max_items: int = 2000,
        gdrive_bin: str = "gdrive",
        runner: CommandRunner | None = None,
        poll_interval: float = 30.0,
    ) -> None:
        self._folder_id = folder_id
        self._max_items = max_items
        self._gdrive_bin = gdrive_bin
        self._runner = runner or _default_runner
        self._poll_interval = poll_interval
        self._known_mimes: dict[str, str] = {}

    @property
    def source_name(self) -> str:
        return "google_drive_readonly"

    def _run_readonly(self, *args: str) -> str:
        if not args or args[0] != "readonly":
            raise PermissionError("GDriveCLIAdapter only allows 'gdrive readonly' commands")
        if self._runner is _default_runner and shutil.which(self._gdrive_bin) is None:
            raise FileNotFoundError(
                f"'{self._gdrive_bin}' CLI not found on PATH. Ensure the Google Drive CLI is installed."
            )
        return self._runner([self._gdrive_bin, *args])

    def quota(self) -> str:
        """Return human-readable Google Drive storage quota via ``gdrive readonly quota``."""
        return self._run_readonly("readonly", "quota").strip()

    def list_items(
        self,
        folder_id: str | None = None,
        max_items: int | None = None,
    ) -> list[DriveItem]:
        """List Drive items strictly via ``gdrive readonly ls --json``."""
        target_folder = folder_id if folder_id is not None else self._folder_id
        limit = max_items if max_items is not None else self._max_items

        cmd: list[str] = ["readonly", "ls"]
        if target_folder:
            cmd.append(target_folder)
        cmd.extend(["--max", str(limit), "--json"])

        raw_out = self._run_readonly(*cmd).strip()
        if not raw_out:
            return []
        payload = json.loads(raw_out)
        items = [DriveItem.from_gdrive_json(entry) for entry in payload]
        for item in items:
            self._known_mimes[item.id] = item.mime_type
        return items

    def audit(
        self,
        folder_id: str | None = None,
        max_items: int | None = None,
    ) -> DriveAuditReport:
        """Run a strictly read-only duplicate & storage audit on Google Drive."""
        items = self.list_items(folder_id=folder_id, max_items=max_items)
        return audit_drive_items(items)

    def scan(self) -> Iterator[DriveEvent]:
        """Yield ``CREATED`` events for non-folder items returned by :meth:`list_items`."""
        for item in self.list_items():
            if item.is_folder:
                continue
            mtime: float | None = None
            if item.modified_time:
                try:
                    mtime = datetime.fromisoformat(
                        item.modified_time.replace("Z", "+00:00")
                    ).timestamp()
                except ValueError:
                    mtime = None
            yield DriveEvent(
                event_type=EventType.CREATED,
                file_id=f"gdrive:{item.id}",
                path=f"gdrive://{item.id}/{item.name}",
                source=self.source_name,
                mime_type=item.mime_type,
                size=item.size,
                modified_time=mtime,
                metadata={
                    "gdrive_id": item.id,
                    "name": item.name,
                    "parents": list(item.parents),
                },
            )

    def watch(
        self,
        on_event: Callable[[DriveEvent], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        """Poll ``list_items`` read-only until ``stop_event`` is set."""
        stop = stop_event or threading.Event()
        seen: dict[str, tuple[int, str | None]] = {
            item.id: (item.size, item.modified_time)
            for item in self.list_items()
            if not item.is_folder
        }
        while not stop.is_set():
            if stop.wait(timeout=self._poll_interval):
                break
            current_items = [item for item in self.list_items() if not item.is_folder]
            current_map = {item.id: item for item in current_items}
            for item_id, item in current_map.items():
                sig = (item.size, item.modified_time)
                if item_id not in seen:
                    on_event(
                        DriveEvent(
                            event_type=EventType.CREATED,
                            file_id=f"gdrive:{item_id}",
                            path=f"gdrive://{item_id}/{item.name}",
                            source=self.source_name,
                            mime_type=item.mime_type,
                            size=item.size,
                        )
                    )
                elif seen[item_id] != sig:
                    on_event(
                        DriveEvent(
                            event_type=EventType.MODIFIED,
                            file_id=f"gdrive:{item_id}",
                            path=f"gdrive://{item_id}/{item.name}",
                            source=self.source_name,
                            mime_type=item.mime_type,
                            size=item.size,
                        )
                    )
            for deleted_id in set(seen.keys()) - set(current_map.keys()):
                on_event(
                    DriveEvent(
                        event_type=EventType.DELETED,
                        file_id=f"gdrive:{deleted_id}",
                        path=f"gdrive://{deleted_id}",
                        source=self.source_name,
                    )
                )
            seen = {item_id: (item.size, item.modified_time) for item_id, item in current_map.items()}

    def read_content(self, file_id: str, path: str | None = None) -> bytes:
        """Read file bytes via ``gdrive readonly export`` or ``gdrive readonly download``."""
        raw_id = file_id.removeprefix("gdrive:")
        mime = self._known_mimes.get(raw_id, "")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "content.bin"
            if mime in EXPORT_FORMATS:
                fmt = EXPORT_FORMATS[mime]
                self._run_readonly("readonly", "export", raw_id, str(out_path), "--format", fmt)
            else:
                self._run_readonly("readonly", "download", raw_id, "--out", str(out_path))
            return out_path.read_bytes() if out_path.exists() else b""

    def move_file(self, file_id: str, path: str, target_folder: str) -> str:
        """Blocked by design: this adapter is strictly read-only."""
        raise PermissionError(
            "GDriveCLIAdapter is strictly read-only and never modifies or moves Drive files."
        )
