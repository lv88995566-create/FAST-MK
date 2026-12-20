"""Two-tier file deduplication: L1 exact SHA-256 + L2 semantic near-duplicate."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from fast_mk.embedders.base import cosine_similarity
from fast_mk.store import DocumentRecord, SQLiteVectorStore


@dataclass(slots=True)
class DuplicateMatch:
    """Represents an exact or near-duplicate file match."""

    kind: str  # "exact" | "near"
    file_id: str
    path: str
    matched_file_id: str
    matched_path: str
    similarity: float


class DuplicateDetector:
    """Detect exact (SHA-256) and near-duplicate (vector cosine) files."""

    def __init__(self, store: SQLiteVectorStore, near_threshold: float = 0.92) -> None:
        self._store = store
        self._near_threshold = near_threshold

    def check_document(
        self,
        file_id: str,
        path: str,
        sha256: str,
        doc_embedding: Sequence[float] | None = None,
    ) -> list[DuplicateMatch]:
        """Find exact and near duplicates for a single candidate document."""
        matches: list[DuplicateMatch] = []
        exact_ids: set[str] = set()

        # L1: Exact SHA-256 check
        for existing in self._store.find_by_sha256(sha256, exclude_file_id=file_id):
            exact_ids.add(existing.file_id)
            matches.append(
                DuplicateMatch(
                    kind="exact",
                    file_id=file_id,
                    path=path,
                    matched_file_id=existing.file_id,
                    matched_path=existing.path,
                    similarity=1.0,
                )
            )

        # L2: Near-duplicate vector cosine check
        if doc_embedding:
            for existing in self._store.list_documents():
                if existing.file_id == file_id or existing.file_id in exact_ids:
                    continue
                if not existing.doc_embedding or len(existing.doc_embedding) != len(doc_embedding):
                    continue
                sim = cosine_similarity(doc_embedding, existing.doc_embedding)
                if sim >= self._near_threshold:
                    matches.append(
                        DuplicateMatch(
                            kind="near",
                            file_id=file_id,
                            path=path,
                            matched_file_id=existing.file_id,
                            matched_path=existing.path,
                            similarity=sim,
                        )
                    )

        matches.sort(key=lambda m: m.similarity, reverse=True)
        return matches

    def find_all_duplicates(self) -> list[DuplicateMatch]:
        """Scan the entire store and return unique exact and near-duplicate pairs."""
        docs: list[DocumentRecord] = self._store.list_documents()
        matches: list[DuplicateMatch] = []
        for i in range(len(docs)):
            left = docs[i]
            for j in range(i + 1, len(docs)):
                right = docs[j]
                if left.sha256 == right.sha256:
                    matches.append(
                        DuplicateMatch(
                            kind="exact",
                            file_id=left.file_id,
                            path=left.path,
                            matched_file_id=right.file_id,
                            matched_path=right.path,
                            similarity=1.0,
                        )
                    )
                elif (
                    left.doc_embedding
                    and right.doc_embedding
                    and len(left.doc_embedding) == len(right.doc_embedding)
                ):
                    sim = cosine_similarity(left.doc_embedding, right.doc_embedding)
                    if sim >= self._near_threshold:
                        matches.append(
                            DuplicateMatch(
                                kind="near",
                                file_id=left.file_id,
                                path=left.path,
                                matched_file_id=right.file_id,
                                matched_path=right.path,
                                similarity=sim,
                            )
                        )
        matches.sort(key=lambda m: (0 if m.kind == "exact" else 1, -m.similarity))
        return matches
