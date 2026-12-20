"""Abstract interface for cloud and local drive event adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
import threading

from fast_mk.events import DriveEvent


class DriveAdapter(ABC):
    """Base contract for any storage/cloud-drive event source."""

    @property
    @abstractmethod
    def source_name(self) -> str:
        """Identifier of this adapter source (e.g. ``'local'``, ``'google_drive'``)."""

    @abstractmethod
    def scan(self) -> Iterator[DriveEvent]:
        """Yield initial ``CREATED`` events for all existing files in the source."""

    @abstractmethod
    def watch(
        self,
        on_event: Callable[[DriveEvent], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        """Block and emit :class:`DriveEvent` objects until ``stop_event`` is set."""

    @abstractmethod
    def read_content(self, file_id: str, path: str | None = None) -> bytes:
        """Read raw bytes for ``file_id`` (or ``path``)."""

    def move_file(self, file_id: str, path: str, target_folder: str) -> str:
        """Optional hook to move/archive a file to ``target_folder`` and return new path."""
        raise NotImplementedError(f"{self.__class__.__name__} does not implement move_file()")
