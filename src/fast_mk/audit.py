"""Read-only cloud drive duplicate & storage audit engine."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


FOLDER_MIME = "application/vnd.google-apps.folder"


def format_bytes(num_bytes: int) -> str:
    """Format a byte count into a human-readable string."""
    value = float(max(num_bytes, 0))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{value:.2f} PB"


@dataclass(slots=True)
class DriveItem:
    """Normalized metadata record for a cloud drive file or folder."""

    id: str
    name: str
    mime_type: str
    size: int = 0
    modified_time: str | None = None
    md5_checksum: str | None = None
    parents: list[str] = field(default_factory=list)

    @property
    def is_folder(self) -> bool:
        return self.mime_type == FOLDER_MIME

    @classmethod
    def from_gdrive_json(cls, data: Mapping[str, Any]) -> DriveItem:
        return cls(
            id=str(data.get("id", "")),
            name=str(data.get("name", "")),
            mime_type=str(data.get("mimeType", "application/octet-stream")),
            size=int(data["size"]) if data.get("size") not in (None, "") else 0,
            modified_time=str(data["modifiedTime"]) if data.get("modifiedTime") else None,
            md5_checksum=str(data["md5Checksum"]) if data.get("md5Checksum") else None,
            parents=[str(p) for p in (data.get("parents") or [])],
        )


@dataclass(slots=True)
class DuplicateFileGroup:
    """A group of files suspected to be exact duplicates."""

    name: str
    mime_type: str
    size: int
    items: list[DriveItem]

    @property
    def count(self) -> int:
        return len(self.items)

    @property
    def extra_copies(self) -> int:
        return max(len(self.items) - 1, 0)

    @property
    def reclaimable_bytes(self) -> int:
        return self.extra_copies * self.size


@dataclass(slots=True)
class SameNameVersionGroup:
    """Files sharing an identical name but differing in byte size (possible versions)."""

    name: str
    items: list[DriveItem]

    @property
    def sizes(self) -> list[int]:
        return [item.size for item in self.items]


@dataclass(slots=True)
class DuplicateFolderGroup:
    """Folders sharing an identical name."""

    name: str
    items: list[DriveItem]

    @property
    def count(self) -> int:
        return len(self.items)


@dataclass(slots=True)
class DriveAuditReport:
    """Summary report produced by :func:`audit_drive_items` (strictly read-only)."""

    total_items: int
    file_count: int
    folder_count: int
    total_bytes: int
    exact_duplicate_files: list[DuplicateFileGroup]
    same_name_different_size: list[SameNameVersionGroup]
    duplicate_folders: list[DuplicateFolderGroup]
    extension_counts: dict[str, int]

    @property
    def extra_duplicate_file_count(self) -> int:
        return sum(g.extra_copies for g in self.exact_duplicate_files)

    @property
    def reclaimable_bytes(self) -> int:
        return sum(g.reclaimable_bytes for g in self.exact_duplicate_files)

    @property
    def extra_duplicate_folder_count(self) -> int:
        return sum(g.count - 1 for g in self.duplicate_folders)

    def to_dict(self, top_n: int = 20) -> dict[str, Any]:
        """Serialize the audit report to a JSON-friendly dictionary."""
        return {
            "summary": {
                "total_items": self.total_items,
                "file_count": self.file_count,
                "folder_count": self.folder_count,
                "total_bytes": self.total_bytes,
                "total_size_human": format_bytes(self.total_bytes),
                "exact_duplicate_file_groups": len(self.exact_duplicate_files),
                "extra_duplicate_files": self.extra_duplicate_file_count,
                "reclaimable_bytes": self.reclaimable_bytes,
                "reclaimable_size_human": format_bytes(self.reclaimable_bytes),
                "same_name_different_size_groups": len(self.same_name_different_size),
                "duplicate_folder_groups": len(self.duplicate_folders),
                "extra_duplicate_folders": self.extra_duplicate_folder_count,
            },
            "top_extensions": self.extension_counts,
            "top_duplicate_files": [
                {
                    "name": g.name,
                    "count": g.count,
                    "size_bytes": g.size,
                    "reclaimable_bytes": g.reclaimable_bytes,
                    "ids": [item.id for item in g.items],
                }
                for g in self.exact_duplicate_files[:top_n]
            ],
            "duplicate_folders": [
                {
                    "name": g.name,
                    "count": g.count,
                    "ids": [item.id for item in g.items],
                }
                for g in self.duplicate_folders[:top_n]
            ],
            "same_name_different_size": [
                {
                    "name": g.name,
                    "count": len(g.items),
                    "sizes": g.sizes,
                    "ids": [item.id for item in g.items],
                }
                for g in self.same_name_different_size[:top_n]
            ],
        }


def audit_drive_items(items: Iterable[DriveItem]) -> DriveAuditReport:
    """Analyze a collection of :class:`DriveItem` records for duplicates and storage usage."""
    all_items = list(items)
    files = [item for item in all_items if not item.is_folder]
    folders = [item for item in all_items if item.is_folder]

    exact_buckets: dict[tuple[object, ...], list[DriveItem]] = defaultdict(list)
    name_buckets: dict[str, list[DriveItem]] = defaultdict(list)
    ext_counter: Counter[str] = Counter()
    total_bytes = 0

    for item in files:
        total_bytes += item.size
        if item.md5_checksum:
            key: tuple[object, ...] = ("md5", item.md5_checksum)
        else:
            key = ("meta", item.name, item.size, item.mime_type)
        exact_buckets[key].append(item)
        name_buckets[item.name].append(item)

        if "." in item.name and not item.name.endswith("."):
            ext = "." + item.name.rsplit(".", 1)[-1].lower()
        else:
            ext = f"({item.mime_type.split('.')[-1]})"
        ext_counter[ext] += 1

    exact_groups = [
        DuplicateFileGroup(
            name=grp[0].name,
            mime_type=grp[0].mime_type,
            size=grp[0].size,
            items=grp,
        )
        for grp in exact_buckets.values()
        if len(grp) > 1
    ]
    exact_groups.sort(key=lambda g: (g.reclaimable_bytes, g.count), reverse=True)

    version_groups = [
        SameNameVersionGroup(name=name, items=grp)
        for name, grp in name_buckets.items()
        if len(grp) > 1 and len({i.size for i in grp}) > 1
    ]
    version_groups.sort(key=lambda g: len(g.items), reverse=True)

    folder_buckets: dict[str, list[DriveItem]] = defaultdict(list)
    for folder in folders:
        folder_buckets[folder.name].append(folder)

    dup_folders = [
        DuplicateFolderGroup(name=name, items=grp)
        for name, grp in folder_buckets.items()
        if len(grp) > 1
    ]
    dup_folders.sort(key=lambda g: (g.count, g.name), reverse=True)

    return DriveAuditReport(
        total_items=len(all_items),
        file_count=len(files),
        folder_count=len(folders),
        total_bytes=total_bytes,
        exact_duplicate_files=exact_groups,
        same_name_different_size=version_groups,
        duplicate_folders=dup_folders,
        extension_counts=dict(ext_counter.most_common(15)),
    )


def format_audit_report(report: DriveAuditReport, top_n: int = 10) -> str:
    """Format a :class:`DriveAuditReport` into a concise Traditional Chinese summary."""
    lines = [
        f"掃描項目：{report.total_items} 筆（檔案 {report.file_count} 個、資料夾 {report.folder_count} 個，總計 {format_bytes(report.total_bytes)}）",
        (
            f"完全重複檔案：{len(report.exact_duplicate_files)} 組"
            f"（多出 {report.extra_duplicate_file_count} 份，預估可省 {format_bytes(report.reclaimable_bytes)}）"
        ),
        f"同名不同大小：{len(report.same_name_different_size)} 組",
        f"重複名稱資料夾：{len(report.duplicate_folders)} 組（多出 {report.extra_duplicate_folder_count} 個）",
    ]
    if report.exact_duplicate_files:
        lines.append("")
        lines.append(f"重複佔空間前 {min(top_n, len(report.exact_duplicate_files))} 組：")
        for g in report.exact_duplicate_files[:top_n]:
            lines.append(
                f"  - [{g.count}份 | 可省 {format_bytes(g.reclaimable_bytes)} | 單檔 {format_bytes(g.size)}] {g.name}"
            )
    if report.duplicate_folders:
        lines.append("")
        lines.append(f"重複資料夾前 {min(top_n, len(report.duplicate_folders))} 組：")
        for g in report.duplicate_folders[:top_n]:
            lines.append(f"  - [{g.count}份] {g.name}")
    return "\n".join(lines)
