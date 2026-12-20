"""FAST-MK: 雲端硬碟事件處理庫（檔案查重、語意搜尋、自動歸檔）."""

from fast_mk.adapters import DriveAdapter, GoogleDriveAdapter, LocalFolderAdapter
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
    "DriveEvent",
    "DuplicateDetector",
    "DuplicateMatch",
    "Embedder",
    "EmbedderConfig",
    "EventBus",
    "EventType",
    "FastMKConfig",
    "FastMKPipeline",
    "GoogleDriveAdapter",
    "HashingEmbedder",
    "LocalFolderAdapter",
    "OpenAICompatibleEmbedder",
    "ProcessingResult",
    "SQLiteVectorStore",
    "SearchHit",
    "SentenceTransformerEmbedder",
    "create_embedder",
]
__version__ = "0.1.0"
