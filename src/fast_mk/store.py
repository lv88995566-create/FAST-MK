"""Embedded SQLite vector & metadata store for FAST-MK."""

from __future__ import annotations

from array import array
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from fast_mk.embedders.base import Vector, cosine_similarity


def _pack_vector(vec: Sequence[float] | None) -> bytes | None:
    if not vec:
        return None
    return array("f", (float(x) for x in vec)).tobytes()


def _unpack_vector(blob: bytes | None) -> Vector:
    if not blob:
        return []
    arr = array("f")
    arr.frombytes(blob)
    return list(arr)


@dataclass(slots=True)
class DocumentRecord:
    """Stored document metadata and document-level embedding."""

    file_id: str
    path: str
    source: str
    sha256: str
    mime_type: str
    size: int
    modified_time: float | None
    model_name: str
    doc_embedding: Vector = field(default_factory=list)
    category: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    updated_at: str = ""


@dataclass(slots=True)
class SearchHit:
    """A semantic search match at chunk granularity."""

    file_id: str
    path: str
    source: str
    chunk_index: int
    text: str
    score: float
    category: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SQLiteVectorStore:
    """Zero-server persistent SQLite store for file hashes, chunks, and vectors.

    Stores float32 vectors in SQLite BLOBs and performs vectorized cosine search
    (using NumPy when available, or pure Python fallback otherwise).
    """

    def __init__(self, db_path: str | Path = ".fast_mk/index.db") -> None:
        self._db_path_str = str(db_path)
        if self._db_path_str != ":memory:":
            Path(self._db_path_str).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path_str, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    file_id TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    source TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    modified_time REAL,
                    model_name TEXT NOT NULL,
                    doc_embedding BLOB,
                    category TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_sha256 ON documents(sha256);
                CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    start_char INTEGER NOT NULL,
                    end_char INTEGER NOT NULL,
                    embedding BLOB NOT NULL,
                    FOREIGN KEY (file_id) REFERENCES documents(file_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_file_id ON chunks(file_id);
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteVectorStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def upsert_document(
        self,
        doc: DocumentRecord,
        chunks: Sequence[tuple[int, str, int, int, Vector]],
    ) -> None:
        """Insert or replace a document and all of its chunks atomically."""
        now = doc.updated_at or datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO documents (
                    file_id, path, source, sha256, mime_type, size,
                    modified_time, model_name, doc_embedding, category,
                    metadata_json, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(file_id) DO UPDATE SET
                    path = excluded.path,
                    source = excluded.source,
                    sha256 = excluded.sha256,
                    mime_type = excluded.mime_type,
                    size = excluded.size,
                    modified_time = excluded.modified_time,
                    model_name = excluded.model_name,
                    doc_embedding = excluded.doc_embedding,
                    category = excluded.category,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    doc.file_id,
                    doc.path,
                    doc.source,
                    doc.sha256,
                    doc.mime_type,
                    doc.size,
                    doc.modified_time,
                    doc.model_name,
                    _pack_vector(doc.doc_embedding),
                    doc.category,
                    json.dumps(doc.metadata, ensure_ascii=False),
                    now,
                ),
            )
            self._conn.execute("DELETE FROM chunks WHERE file_id = ?", (doc.file_id,))
            if chunks:
                self._conn.executemany(
                    """
                    INSERT INTO chunks (file_id, chunk_index, text, start_char, end_char, embedding)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (doc.file_id, idx, text, start, end, _pack_vector(vec))
                        for idx, text, start, end, vec in chunks
                    ],
                )

    def update_document_path(self, file_id: str, new_path: str, category: str | None = None) -> bool:
        """Update a document's path (and optionally category) after a move/rename event."""
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            if category is not None:
                cur = self._conn.execute(
                    "UPDATE documents SET path = ?, category = ?, updated_at = ? WHERE file_id = ?",
                    (new_path, category, now, file_id),
                )
            else:
                cur = self._conn.execute(
                    "UPDATE documents SET path = ?, updated_at = ? WHERE file_id = ?",
                    (new_path, now, file_id),
                )
            return cur.rowcount > 0

    def delete_document(self, file_id: str) -> bool:
        """Delete a document and cascade-delete all of its chunks."""
        with self._conn:
            cur = self._conn.execute("DELETE FROM documents WHERE file_id = ?", (file_id,))
            return cur.rowcount > 0

    def _row_to_document(self, row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            file_id=row["file_id"],
            path=row["path"],
            source=row["source"],
            sha256=row["sha256"],
            mime_type=row["mime_type"],
            size=int(row["size"]),
            modified_time=row["modified_time"],
            model_name=row["model_name"],
            doc_embedding=_unpack_vector(row["doc_embedding"]),
            category=row["category"],
            metadata=json.loads(row["metadata_json"] or "{}"),
            updated_at=row["updated_at"],
        )

    def get_document(self, file_id: str) -> DocumentRecord | None:
        row = self._conn.execute(
            "SELECT * FROM documents WHERE file_id = ?", (file_id,)
        ).fetchone()
        return self._row_to_document(row) if row else None

    def get_document_by_path(self, path: str) -> DocumentRecord | None:
        row = self._conn.execute("SELECT * FROM documents WHERE path = ?", (path,)).fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, source: str | None = None) -> list[DocumentRecord]:
        if source:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE source = ? ORDER BY path", (source,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM documents ORDER BY path").fetchall()
        return [self._row_to_document(r) for r in rows]

    def find_by_sha256(self, sha256: str, exclude_file_id: str | None = None) -> list[DocumentRecord]:
        """Return documents matching ``sha256``, optionally excluding ``exclude_file_id``."""
        if exclude_file_id:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE sha256 = ? AND file_id != ?",
                (sha256, exclude_file_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM documents WHERE sha256 = ?", (sha256,)
            ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def search_chunks(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        source: str | None = None,
        category: str | None = None,
        min_score: float = 0.0,
    ) -> list[SearchHit]:
        """Return top-K chunks ranked by cosine similarity against ``query_vector``."""
        sql = """
            SELECT c.file_id, c.chunk_index, c.text, c.embedding,
                   d.path, d.source, d.category, d.metadata_json
            FROM chunks c
            JOIN documents d ON d.file_id = c.file_id
        """
        clauses: list[str] = []
        params: list[Any] = []
        if source:
            clauses.append("d.source = ?")
            params.append(source)
        if category:
            clauses.append("d.category = ?")
            params.append(category)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)

        rows = self._conn.execute(sql, params).fetchall()
        hits: list[SearchHit] = []
        for row in rows:
            vec = _unpack_vector(row["embedding"])
            if len(vec) != len(query_vector):
                continue
            score = cosine_similarity(query_vector, vec)
            if score >= min_score:
                hits.append(
                    SearchHit(
                        file_id=row["file_id"],
                        path=row["path"],
                        source=row["source"],
                        chunk_index=int(row["chunk_index"]),
                        text=row["text"],
                        score=score,
                        category=row["category"],
                        metadata=json.loads(row["metadata_json"] or "{}"),
                    )
                )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def stats(self) -> dict[str, int]:
        """Return summary counts of indexed documents and chunks."""
        doc_count = int(self._conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0])
        chunk_count = int(self._conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        return {"documents": doc_count, "chunks": chunk_count}
