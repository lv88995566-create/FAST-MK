"""Local filesystem adapter with optional watchdog live monitoring and polling fallback."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
import shutil
import threading
import time

from fast_mk.adapters.base import DriveAdapter
from fast_mk.events import DriveEvent, EventType
from fast_mk.extractors import guess_mime_type


DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {".git", ".fast_mk", "__pycache__", ".venv", "venv", "node_modules"}
)


class LocalFolderAdapter(DriveAdapter):
    """Monitor a local directory and normalize filesystem changes into :class:`DriveEvent`s.

    Uses ``watchdog`` automatically when installed (``pip install 'fast-mk[watch]'``),
    and transparently falls back to a lightweight polling loop otherwise.
    """

    def __init__(
        self,
        root_dir: str | Path,
        recursive: bool = True,
        ignore_dirs: Iterable[str] = DEFAULT_IGNORE_DIRS,
        poll_interval: float = 1.0,
        prefer_watchdog: bool = True,
    ) -> None:
        self._root = Path(root_dir).resolve()
        self._recursive = recursive
        self._ignore_dirs = frozenset(ignore_dirs)
        self._poll_interval = poll_interval
        self._prefer_watchdog = prefer_watchdog

    @property
    def root_dir(self) -> Path:
        return self._root

    @property
    def source_name(self) -> str:
        return "local"

    def _is_ignored(self, path: Path) -> bool:
        try:
            rel_parts = path.resolve().relative_to(self._root).parts
        except ValueError:
            return True
        return any(part in self._ignore_dirs or part.startswith(".") for part in rel_parts)

    def _file_id(self, path: Path) -> str:
        return f"local:{path.resolve().relative_to(self._root).as_posix()}"

    def _make_event(
        self,
        event_type: EventType,
        path: Path,
        old_path: Path | None = None,
    ) -> DriveEvent:
        resolved = path.resolve()
        size: int | None = None
        mtime: float | None = None
        if event_type != EventType.DELETED and resolved.exists() and resolved.is_file():
            stat = resolved.stat()
            size = stat.st_size
            mtime = stat.st_mtime
        return DriveEvent(
            event_type=event_type,
            file_id=self._file_id(resolved),
            path=str(resolved),
            old_path=str(old_path.resolve()) if old_path else None,
            source=self.source_name,
            mime_type=guess_mime_type(resolved),
            size=size,
            modified_time=mtime,
        )

    def _iter_files(self) -> Iterator[Path]:
        if not self._root.exists():
            return
        iterator = self._root.rglob("*") if self._recursive else self._root.glob("*")
        for item in sorted(iterator):
            if item.is_file() and not self._is_ignored(item):
                yield item

    def scan(self) -> Iterator[DriveEvent]:
        for file_path in self._iter_files():
            yield self._make_event(EventType.CREATED, file_path)

    def read_content(self, file_id: str, path: str | None = None) -> bytes:
        if path:
            target = Path(path)
        else:
            rel = file_id.removeprefix("local:")
            target = self._root / rel
        return target.read_bytes()

    def move_file(self, file_id: str, path: str, target_folder: str) -> str:
        src = Path(path)
        dest_dir = Path(target_folder)
        if not dest_dir.is_absolute():
            dest_dir = self._root / dest_dir
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / src.name
        counter = 1
        while dest.exists() and dest.resolve() != src.resolve():
            dest = dest_dir / f"{src.stem}_{counter}{src.suffix}"
            counter += 1
        if dest.resolve() != src.resolve():
            shutil.move(str(src), str(dest))
        return str(dest.resolve())

    def watch(
        self,
        on_event: Callable[[DriveEvent], None],
        stop_event: threading.Event | None = None,
    ) -> None:
        stop = stop_event or threading.Event()
        if self._prefer_watchdog:
            try:
                self._watch_with_watchdog(on_event, stop)
                return
            except ImportError:
                pass
        self._watch_with_polling(on_event, stop)

    def _watch_with_watchdog(
        self,
        on_event: Callable[[DriveEvent], None],
        stop_event: threading.Event,
    ) -> None:
        from watchdog.events import FileSystemEvent, FileSystemEventHandler  # type: ignore[import-not-found]
        from watchdog.observers import Observer  # type: ignore[import-not-found]

        adapter = self

        class _Handler(FileSystemEventHandler):
            def on_created(self, event: FileSystemEvent) -> None:
                if event.is_directory:
                    return
                p = Path(str(event.src_path))
                if not adapter._is_ignored(p):
                    on_event(adapter._make_event(EventType.CREATED, p))

            def on_modified(self, event: FileSystemEvent) -> None:
                if event.is_directory:
                    return
                p = Path(str(event.src_path))
                if not adapter._is_ignored(p):
                    on_event(adapter._make_event(EventType.MODIFIED, p))

            def on_deleted(self, event: FileSystemEvent) -> None:
                if event.is_directory:
                    return
                p = Path(str(event.src_path))
                if not adapter._is_ignored(p):
                    on_event(adapter._make_event(EventType.DELETED, p))

            def on_moved(self, event: FileSystemEvent) -> None:
                if event.is_directory:
                    return
                src = Path(str(event.src_path))
                dst = Path(str(event.dest_path))
                if not adapter._is_ignored(dst):
                    on_event(adapter._make_event(EventType.MOVED, dst, old_path=src))

        observer = Observer()
        observer.schedule(_Handler(), str(self._root), recursive=self._recursive)
        observer.start()
        try:
            while not stop_event.is_set():
                stop_event.wait(timeout=0.25)
        finally:
            observer.stop()
            observer.join()

    def _watch_with_polling(
        self,
        on_event: Callable[[DriveEvent], None],
        stop_event: threading.Event,
    ) -> None:
        snapshot: dict[Path, tuple[int, float]] = {}
        for p in self._iter_files():
            st = p.stat()
            snapshot[p.resolve()] = (st.st_size, st.st_mtime)

        while not stop_event.is_set():
            if stop_event.wait(timeout=self._poll_interval):
                break
            current: dict[Path, tuple[int, float]] = {}
            for p in self._iter_files():
                try:
                    st = p.stat()
                except FileNotFoundError:
                    continue
                current[p.resolve()] = (st.st_size, st.st_mtime)

            # Detect created & modified
            for path, sig in current.items():
                if path not in snapshot:
                    on_event(self._make_event(EventType.CREATED, path))
                elif snapshot[path] != sig:
                    on_event(self._make_event(EventType.MODIFIED, path))

            # Detect deleted
            for old_path in set(snapshot.keys()) - set(current.keys()):
                on_event(self._make_event(EventType.DELETED, old_path))

            snapshot = current
            time.sleep(0)
