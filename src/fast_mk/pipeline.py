"""End-to-end event processing pipeline for FAST-MK."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import threading

from fast_mk.adapters.base import DriveAdapter
from fast_mk.chunking import chunk_text
from fast_mk.classifier import ArchiveDecision, AutoArchiver
from fast_mk.config import FastMKConfig
from fast_mk.dedup import DuplicateDetector, DuplicateMatch
from fast_mk.embedders import Embedder, create_embedder, mean_pool
from fast_mk.events import DriveEvent, EventBus, EventType
from fast_mk.extractors import (
    compute_sha256_bytes,
    extract_text_from_bytes,
    guess_mime_type,
)
from fast_mk.store import DocumentRecord, SQLiteVectorStore, SearchHit


@dataclass(slots=True)
class ProcessingResult:
    """Structured outcome returned after handling a single :class:`DriveEvent`."""

    event_type: EventType
    file_id: str
    path: str
    indexed: bool = False
    deleted: bool = False
    chunk_count: int = 0
    sha256: str | None = None
    duplicates: list[DuplicateMatch] = field(default_factory=list)
    archive_decision: ArchiveDecision | None = None
    skipped_reason: str | None = None


class FastMKPipeline:
    """Orchestrates event ingestion, deduplication, semantic search, and auto-archiving."""

    def __init__(
        self,
        config: FastMKConfig | None = None,
        embedder: Embedder | None = None,
        store: SQLiteVectorStore | None = None,
        event_bus: EventBus | None = None,
    ) -> None:
        self.config = config or FastMKConfig()
        self.embedder = embedder or create_embedder(self.config.embedder)
        self.store = store or SQLiteVectorStore(self.config.db_path)
        self.event_bus = event_bus or EventBus()
        self.dedup = DuplicateDetector(
            self.store, near_threshold=self.config.near_duplicate_threshold
        )
        self.archiver = AutoArchiver(
            embedder=self.embedder,
            categories=self.config.categories,
            threshold=self.config.archive_threshold,
        )
        self.event_bus.subscribe(self.process_event)

    def close(self) -> None:
        self.store.close()

    def __enter__(self) -> FastMKPipeline:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _load_bytes(self, event: DriveEvent, adapter: DriveAdapter | None = None) -> bytes | None:
        if event.content is not None:
            return event.content
        if adapter is not None:
            return adapter.read_content(event.file_id, path=event.path)
        p = Path(event.path)
        if p.exists() and p.is_file():
            return p.read_bytes()
        return None

    def process_event(
        self,
        event: DriveEvent,
        adapter: DriveAdapter | None = None,
    ) -> ProcessingResult:
        """Process a single normalized :class:`DriveEvent`."""
        if event.event_type == EventType.DELETED:
            removed = self.store.delete_document(event.file_id)
            return ProcessingResult(
                event_type=event.event_type,
                file_id=event.file_id,
                path=event.path,
                deleted=removed,
            )

        if event.event_type == EventType.MOVED and event.old_path:
            existing = self.store.get_document_by_path(event.old_path)
            if existing is not None:
                # Re-key if file_id changed (e.g. local path-based ID)
                if existing.file_id == event.file_id:
                    self.store.update_document_path(existing.file_id, event.path)
                    return ProcessingResult(
                        event_type=event.event_type,
                        file_id=event.file_id,
                        path=event.path,
                        indexed=True,
                        sha256=existing.sha256,
                    )
                self.store.delete_document(existing.file_id)

        raw = self._load_bytes(event, adapter=adapter)
        if raw is None:
            return ProcessingResult(
                event_type=event.event_type,
                file_id=event.file_id,
                path=event.path,
                skipped_reason="file content unavailable",
            )

        sha256 = compute_sha256_bytes(raw)
        mime_type = event.mime_type or guess_mime_type(event.path)
        text = extract_text_from_bytes(raw, event.path, mime_type=mime_type)

        chunks = chunk_text(
            text,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        chunk_vectors = (
            self.embedder.embed_documents([c.text for c in chunks]) if chunks else []
        )
        doc_embedding = mean_pool(chunk_vectors) if chunk_vectors else []

        duplicates = self.dedup.check_document(
            file_id=event.file_id,
            path=event.path,
            sha256=sha256,
            doc_embedding=doc_embedding,
        )

        decision: ArchiveDecision | None = None
        category: str | None = None
        final_path = event.path

        if doc_embedding and self.config.categories:
            decision = self.archiver.classify(doc_embedding)
            if decision.should_archive:
                category = decision.category
                if self.config.auto_archive_enabled and self.config.archive_base_dir:
                    if event.source == "local":
                        decision = self.archiver.archive_local_file(
                            source_path=event.path,
                            archive_base_dir=self.config.archive_base_dir,
                            decision=decision,
                            dry_run=False,
                        )
                        if decision.moved and decision.destination_path:
                            final_path = decision.destination_path
                    elif adapter is not None and decision.category:
                        final_path = adapter.move_file(
                            event.file_id, event.path, decision.category
                        )
                        decision.destination_path = final_path
                        decision.moved = True

        record = DocumentRecord(
            file_id=event.file_id,
            path=final_path,
            source=event.source,
            sha256=sha256,
            mime_type=mime_type,
            size=event.size if event.size is not None else len(raw),
            modified_time=event.modified_time,
            model_name=self.embedder.model_name,
            doc_embedding=doc_embedding,
            category=category,
            metadata=dict(event.metadata),
        )
        chunk_rows = [
            (c.index, c.text, c.start_char, c.end_char, vec)
            for c, vec in zip(chunks, chunk_vectors)
        ]
        self.store.upsert_document(record, chunk_rows)

        return ProcessingResult(
            event_type=event.event_type,
            file_id=event.file_id,
            path=final_path,
            indexed=True,
            chunk_count=len(chunk_rows),
            sha256=sha256,
            duplicates=duplicates,
            archive_decision=decision,
        )

    def scan_adapter(self, adapter: DriveAdapter) -> list[ProcessingResult]:
        """Scan all existing files from ``adapter`` and index them."""
        results: list[ProcessingResult] = []
        for event in adapter.scan():
            results.append(self.process_event(event, adapter=adapter))
        return results

    def watch_adapter(
        self,
        adapter: DriveAdapter,
        stop_event: threading.Event | None = None,
        on_result: object | None = None,
    ) -> None:
        """Continuously watch ``adapter`` and process incoming drive events."""

        def _handle(ev: DriveEvent) -> None:
            res = self.process_event(ev, adapter=adapter)
            if callable(on_result):
                on_result(res)

        adapter.watch(on_event=_handle, stop_event=stop_event)

    def search(
        self,
        query: str,
        top_k: int = 5,
        source: str | None = None,
        category: str | None = None,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        """Run semantic search across all indexed file chunks."""
        query_vec = self.embedder.embed_query(query)
        return self.store.search_chunks(
            query_vector=query_vec,
            top_k=top_k,
            source=source,
            category=category,
            min_score=min_score,
        )

    def find_duplicates(self) -> list[DuplicateMatch]:
        """Return all exact and near-duplicate pairs currently in the index."""
        return self.dedup.find_all_duplicates()

    def suggest_archive(self, file_id: str) -> ArchiveDecision:
        """Return an auto-archive classification recommendation for an indexed document."""
        doc = self.store.get_document(file_id)
        if doc is None or not doc.doc_embedding:
            return ArchiveDecision(category=None, score=0.0, should_archive=False)
        return self.archiver.classify(doc.doc_embedding)

    def apply_archive(
        self,
        file_id: str,
        archive_base_dir: str | Path | None = None,
        dry_run: bool = True,
    ) -> ArchiveDecision:
        """Suggest or execute archiving for an indexed local document."""
        doc = self.store.get_document(file_id)
        if doc is None or not doc.doc_embedding:
            return ArchiveDecision(category=None, score=0.0, should_archive=False)

        decision = self.archiver.classify(doc.doc_embedding)
        base = archive_base_dir or self.config.archive_base_dir
        if not decision.should_archive or not base:
            return decision

        decision = self.archiver.archive_local_file(
            source_path=doc.path,
            archive_base_dir=base,
            decision=decision,
            dry_run=dry_run,
        )
        if decision.moved and decision.destination_path:
            self.store.update_document_path(
                doc.file_id, decision.destination_path, category=decision.category
            )
        return decision
