"""FAST-MK: 雲端硬碟事件處理庫（檔案查重、語意搜尋、自動歸檔）."""

from fast_mk.adapters import DriveAdapter, GDriveCLIAdapter, GoogleDriveAdapter, LocalFolderAdapter
from fast_mk.audit import (
    DriveAuditReport,
    DriveItem,
    DuplicateFileGroup,
    DuplicateFolderGroup,
    SameNameVersionGroup,
    audit_drive_items,
    format_audit_report,
)
from fast_mk.classifier import ArchiveDecision, AutoArchiver
from fast_mk.config import EmbedderConfig, FastMKConfig
from fast_mk.dedup import DuplicateDetector, DuplicateMatch
from fast_mk.embedders import (
    Embedder,
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    create_embedder,
)
from fast_mk.events import DriveEvent, EventBus, EventType
from fast_mk.pipeline import FastMKPipeline, ProcessingResult
from fast_mk.store import DocumentRecord, SQLiteVectorStore, SearchHit

__all__ = [
    "ArchiveDecision",
    "AutoArchiver",
    "DocumentRecord",
    "DriveAdapter",
    "DriveAuditReport",
    "DriveEvent",
    "DriveItem",
    "DuplicateDetector",
    "DuplicateFileGroup",
    "DuplicateFolderGroup",
    "DuplicateMatch",
    "Embedder",
    "EmbedderConfig",
    "EventBus",
    "EventType",
    "FastMKConfig",
    "FastMKPipeline",
    "GDriveCLIAdapter",
    "GoogleDriveAdapter",
    "HashingEmbedder",
    "LocalFolderAdapter",
    "OpenAICompatibleEmbedder",
    "ProcessingResult",
    "SQLiteVectorStore",
    "SameNameVersionGroup",
    "SearchHit",
    "SentenceTransformerEmbedder",
    "audit_drive_items",
    "create_embedder",
    "format_audit_report",
]
__version__ = "0.1.0"
