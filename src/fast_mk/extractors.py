"""File hashing and text extraction utilities."""

from __future__ import annotations

import hashlib
import io
import mimetypes
from pathlib import Path


TEXT_EXTENSIONS: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".markdown",
        ".rst",
        ".csv",
        ".tsv",
        ".json",
        ".yaml",
        ".yml",
        ".toml",
        ".ini",
        ".cfg",
        ".log",
        ".xml",
        ".html",
        ".htm",
        ".py",
        ".js",
        ".ts",
        ".tsx",
        ".jsx",
        ".java",
        ".go",
        ".rs",
        ".c",
        ".cpp",
        ".h",
        ".hpp",
        ".cs",
        ".sh",
        ".sql",
    }
)


def compute_sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of ``data``."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(path: str | Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 digest of a file on disk without loading it all into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def guess_mime_type(path: str | Path) -> str:
    """Guess a MIME type for ``path``, falling back to ``application/octet-stream``."""
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp950", "big5", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PDF extraction requires 'pypdf'. Install with: pip install 'fast-mk[docs]'"
        ) from exc
    reader = PdfReader(io.BytesIO(data))
    parts = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(p.strip() for p in parts if p.strip())


def _extract_docx(data: bytes) -> str:
    try:
        from docx import Document  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "DOCX extraction requires 'python-docx'. Install with: pip install 'fast-mk[docs]'"
        ) from exc
    doc = Document(io.BytesIO(data))
    parts = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
    return "\n".join(parts)


def extract_text_from_bytes(data: bytes, path: str | Path, mime_type: str | None = None) -> str:
    """Extract UTF-8 text from raw file bytes based on extension or MIME type.

    Unsupported binary files return an empty string so they can still be indexed
    by metadata and SHA-256 for exact deduplication.
    """
    suffix = Path(path).suffix.lower()
    mime = (mime_type or guess_mime_type(path)).lower()

    if suffix in TEXT_EXTENSIONS or mime.startswith("text/") or mime in {
        "application/json",
        "application/xml",
        "application/javascript",
    }:
        return _decode_text(data)

    if suffix == ".pdf" or mime == "application/pdf":
        return _extract_pdf(data)

    if suffix == ".docx" or mime == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return _extract_docx(data)

    return ""


def extract_text_from_file(path: str | Path, mime_type: str | None = None) -> str:
    """Read ``path`` from disk and extract its text content."""
    file_path = Path(path)
    return extract_text_from_bytes(file_path.read_bytes(), file_path, mime_type=mime_type)
