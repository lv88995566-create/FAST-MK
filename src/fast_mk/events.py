"""Core drive event models and synchronous event bus."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class EventType(str, Enum):
    """Normalized cloud/local drive event types."""

    CREATED = "created"
    MODIFIED = "modified"
    MOVED = "moved"
    DELETED = "deleted"


@dataclass(slots=True)
class DriveEvent:
    """Normalized event emitted by any :class:`DriveAdapter`.

    Adapters (local folder watcher, Google Drive Changes API, S3/GCS webhooks, etc.)
    translate provider-specific payloads into this uniform event model.
    """

    event_type: EventType
    file_id: str
    path: str
    source: str = "local"
    old_path: str | None = None
    mime_type: str | None = None
    size: int | None = None
    modified_time: float | None = None
    content: bytes | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


EventHandler = Callable[[DriveEvent], Any]


class EventBus:
    """Lightweight pub/sub event bus for routing :class:`DriveEvent` instances."""

    def __init__(self) -> None:
        self._handlers: dict[EventType | None, list[EventHandler]] = {}

    def subscribe(self, handler: EventHandler, event_type: EventType | None = None) -> None:
        """Subscribe ``handler`` to a specific ``event_type`` or all events when ``None``."""
        self._handlers.setdefault(event_type, []).append(handler)

    def unsubscribe(self, handler: EventHandler, event_type: EventType | None = None) -> None:
        """Remove a previously subscribed handler if present."""
        handlers = self._handlers.get(event_type)
        if handlers and handler in handlers:
            handlers.remove(handler)

    def publish(self, event: DriveEvent) -> list[Any]:
        """Dispatch ``event`` to matching subscribers and collect their return values."""
        results: list[Any] = []
        for handler in self._handlers.get(event.event_type, ()):
            results.append(handler(event))
        for handler in self._handlers.get(None, ()):
            results.append(handler(event))
        return results
