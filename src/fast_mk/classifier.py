"""Semantic auto-archiver that classifies files into target folders."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import shutil

from fast_mk.embedders.base import Embedder, Vector, cosine_similarity


@dataclass(slots=True)
class ArchiveDecision:
    """Recommended or executed auto-archive decision for a document."""

    category: str | None
    score: float
    should_archive: bool
    destination_path: str | None = None
    moved: bool = False


class AutoArchiver:
    """Classify documents against semantic category prototypes and optionally move them."""

    def __init__(
        self,
        embedder: Embedder,
        categories: Mapping[str, str],
        threshold: float = 0.55,
    ) -> None:
        self._embedder = embedder
        self._categories = dict(categories)
        self._threshold = threshold
        self._prototypes: dict[str, Vector] | None = None

    @property
    def categories(self) -> dict[str, str]:
        return dict(self._categories)

    def _ensure_prototypes(self) -> dict[str, Vector]:
        if self._prototypes is not None:
            return self._prototypes
        if not self._categories:
            self._prototypes = {}
            return self._prototypes

        names = list(self._categories.keys())
        prompts = [f"{name}: {desc}" for name, desc in self._categories.items()]
        vectors = self._embedder.embed_documents(prompts)
        self._prototypes = dict(zip(names, vectors))
        return self._prototypes

    def classify(self, doc_embedding: Sequence[float]) -> ArchiveDecision:
        """Pick the closest category for ``doc_embedding`` above ``threshold``."""
        if not doc_embedding or not self._categories:
            return ArchiveDecision(category=None, score=0.0, should_archive=False)

        prototypes = self._ensure_prototypes()
        best_name: str | None = None
        best_score = -1.0
        for name, proto_vec in prototypes.items():
            if len(proto_vec) != len(doc_embedding):
                continue
            score = cosine_similarity(doc_embedding, proto_vec)
            if score > best_score:
                best_score = score
                best_name = name

        if best_name is None or best_score < self._threshold:
            return ArchiveDecision(
                category=best_name,
                score=max(best_score, 0.0),
                should_archive=False,
            )

        return ArchiveDecision(
            category=best_name,
            score=best_score,
            should_archive=True,
        )

    def archive_local_file(
        self,
        source_path: str | Path,
        archive_base_dir: str | Path,
        decision: ArchiveDecision,
        dry_run: bool = False,
    ) -> ArchiveDecision:
        """Move a local file into ``<archive_base_dir>/<category>/`` without overwriting."""
        if not decision.should_archive or not decision.category:
            return decision

        src = Path(source_path)
        if not src.exists():
            return decision

        target_dir = Path(archive_base_dir) / decision.category
        dest = target_dir / src.name
        if dest.resolve() == src.resolve():
            decision.destination_path = str(dest)
            return decision

        # Avoid overwriting an existing file with the same name
        counter = 1
        while dest.exists():
            dest = target_dir / f"{src.stem}_{counter}{src.suffix}"
            counter += 1

        decision.destination_path = str(dest)
        if not dry_run:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dest))
            decision.moved = True
        return decision
