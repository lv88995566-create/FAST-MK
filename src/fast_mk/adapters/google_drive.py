"""Extensible Google Drive v3 adapter (Changes API polling & webhook parsing)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
import io
import threading
from typing import Any

from fast_mk.adapters.base import DriveAdapter
from fast_mk.events import DriveEvent, EventType


GOOGLE_WORKSPACE_EXPORT_MIMES: dict[str, str] = {
    "application/vnd.google-apps.document": "text/plain",
    "application/vnd.google-apps.spreadsheet": "text/csv",
    "application/vnd.google-apps.presentation": "text/plain",
}


class GoogleDriveAdapter(DriveAdapter):
    """Google Drive v3 adapter implementing :class:`DriveAdapter`.

    Can be initialized with an injected ``googleapiclient`` Drive v3 ``service``
    (great for testing or custom auth), or created via :meth:`from_credentials`
    after installing ``pip install 'fast-mk[gdrive]'``.
    """

    def __init__(
        self,
        service: Any,
        folder_id: str | None = None,
        poll_interval: float = 15.0,
        page_token: str | None = None,
    ) -> None:
        self._service = service
        self._folder_id = folder_id
        self._poll_interval = poll_interval
        self._page_token = page_token

    @property
    def source_name(self) -> str:
        return "google_drive"

    @property
    def page_token(self) -> str | None:
        return self._page_token

    @classmethod
    def from_credentials(
        cls,
        credentials: Any,
        folder_id: str | None = None,
        poll_interval: float = 15.0,
    ) -> GoogleDriveAdapter:
        """Build a :class:`GoogleDriveAdapter` from ``google.oauth2`` credentials."""
        try:
            from googleapiclient.discovery import build  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "GoogleDriveAdapter requires google-api-python-client. "
                "Install with: pip install 'fast-mk[gdrive]'"
            ) from exc
        service = build("drive", "v3", credentials=credentials, cache_discovery=False)
        return cls(service=service, folder_id=folder_id, poll_interval=poll_interval)

    def _parse_file_entry(self, item: Mapping[str, Any], event_type: EventType) -> DriveEvent:
        file_id = str(item["id"])
        name = str(item.get("name") or file_id)
        mime_type = item.get("mimeType")
        size = int(item["size"]) if item.get("size") is not None else None
        mtime: float | None = None
        if item.get("modifiedTime"):
            try:
                mtime = datetime.fromisoformat(
                    str(item["modifiedTime"]).replace("Z", "+00:00")
                ).timestamp()
            except ValueError:
                mtime = None
        return DriveEvent(
            event_type=event_type,
            file_id=f"gdrive:{file_id}",
            path=f"gdrive://{file_id}/{name}",
            source=self.source_name,
            mime_type=str(mime_type) if mime_type else None,
            size=size,
            modified_time=mtime,
            metadata={
                "gdrive_id": file_id,
                "name": name,
                "parents": list(item.get("parents") or []),
            },
        )

    def scan(self) -> Iterator[DriveEvent]:
        """List non-trashed files (optionally restricted to ``folder_id``)."""
        query_parts = ["trashed = false", "mimeType != 'application/vnd.google-apps.folder'"]
        if self._folder_id:
            query_parts.append(f"'{self._folder_id}' in parents")
        q = " and ".join(query_parts)

        page_token: str | None = None
        while True:
            resp = (
                self._service.files()
                .list(
                    q=q,
                    fields="nextPageToken, files(id, name, mimeType, size, modifiedTime, parents)",
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in resp.get("files", []):
                yield self._parse_file_entry(item, EventType.CREATED)
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    def poll_changes_once(self) -> list[DriveEvent]:
        """Fetch one batch of incremental changes via the Drive Changes API."""
        if not self._page_token:
            token_resp = self._service.changes().getStartPageToken().execute()
            self._page_token = str(token_resp["startPageToken"])
            return []

        events: list[DriveEvent] = []
        token: str | None = self._page_token
        while token:
            resp = (
                self._service.changes()
                .list(
                    pageToken=token,
                    fields=(
                        "nextPageToken, newStartPageToken, "
                        "changes(fileId, removed, file(id, name, mimeType, size, modifiedTime, trashed, parents))"
                    ),
                )
                .execute()
            )
            for change in resp.get("changes", []):
                raw_id = str(change["fileId"])
                file_obj = change.get("file") or {}
                if change.get("removed") or file_obj.get("trashed"):
                    events.append(
                        DriveEvent(
                            event_type=EventType.DELETED,
                            file_id=f"gdrive:{raw_id}",
                            path=f"gdrive://{raw_id}/{file_obj.get('name', raw_id)}",
                            source=self.source_name,
                            metadata={"gdrive_id": raw_id},
                        )
                    )
                    continue

                if file_obj.get("mimeType") == "application/vnd.google-apps.folder":
                    continue
                if self._folder_id and self._folder_id not in (file_obj.get("parents") or []):
                    continue

                events.append(self._parse_file_entry(file_obj, EventType.MODIFIED))

            if resp.get("newStartPageToken"):
                self._page_token = str(resp["newStartPageToken"])
            token = resp.get("nextPageToken")

        return events

    def watch(
        self,
        on_event: Callable[[DriveEvent], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        stop = stop_event or threading.Event()
        # Prime start page token if unset
        if not self._page_token:
            self.poll_changes_once()
        while not stop.is_set():
            if stop.wait(timeout=self._poll_interval):
                break
            for event in self.poll_changes_once():
                on_event(event)

    def read_content(self, file_id: str, path: str | None = None) -> bytes:
        raw_id = file_id.removeprefix("gdrive:")
        meta = self._service.files().get(fileId=raw_id, fields="mimeType").execute()
        mime = str(meta.get("mimeType") or "")
        if mime in GOOGLE_WORKSPACE_EXPORT_MIMES:
            export_mime = GOOGLE_WORKSPACE_EXPORT_MIMES[mime]
            data = self._service.files().export(fileId=raw_id, mimeType=export_mime).execute()
            return data if isinstance(data, bytes) else str(data).encode("utf-8")

        request = self._service.files().get_media(fileId=raw_id)
        try:
            from googleapiclient.http import MediaIoBaseDownload  # type: ignore[import-not-found]
        except ImportError:
            # Support simple mock/direct execute() clients
            data = request.execute()
            return data if isinstance(data, bytes) else str(data).encode("utf-8")

        buf = io.BytesIO()
        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()
        return buf.getvalue()

    def move_file(self, file_id: str, path: str, target_folder: str) -> str:
        """Move a Drive file into ``target_folder`` (Google Drive folder ID)."""
        raw_id = file_id.removeprefix("gdrive:")
        meta = self._service.files().get(fileId=raw_id, fields="parents, name").execute()
        prev_parents = ",".join(meta.get("parents") or [])
        self._service.files().update(
            fileId=raw_id,
            addParents=target_folder,
            removeParents=prev_parents,
            fields="id, parents",
        ).execute()
        return f"gdrive://{raw_id}/{meta.get('name', raw_id)}"

    @staticmethod
    def parse_webhook_headers(headers: Mapping[str, str]) -> dict[str, str]:
        """Parse Google Drive push notification webhook ``X-Goog-*`` HTTP headers."""
        normalized = {k.lower(): v for k, v in headers.items()}
        return {
            "channel_id": normalized.get("x-goog-channel-id", ""),
            "resource_state": normalized.get("x-goog-resource-state", ""),
            "resource_id": normalized.get("x-goog-resource-id", ""),
            "message_number": normalized.get("x-goog-message-number", ""),
        }
