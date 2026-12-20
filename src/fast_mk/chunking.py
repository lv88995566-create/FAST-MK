"""CJK-friendly sliding-window text chunker."""

from __future__ import annotations

from dataclasses import dataclass
import re


_SPLIT_BOUNDARY_RE = re.compile(r"[\n。！？!?；;.\s]")


@dataclass(slots=True)
class TextChunk:
    """A single indexed text segment extracted from a document."""

    index: int
    text: str
    start_char: int
    end_char: int


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[TextChunk]:
    """Split ``text`` into overlapping chunks preferring sentence/line boundaries.

    Works cleanly for both CJK (Traditional/Simplified Chinese, Japanese) and Latin text
    by using character lengths and preferring punctuation/newline boundaries near the
    target end offset.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    if len(cleaned) <= chunk_size:
        return [TextChunk(index=0, text=cleaned, start_char=0, end_char=len(cleaned))]

    chunks: list[TextChunk] = []
    start = 0
    total_len = len(cleaned)
    idx = 0

    while start < total_len:
        target_end = min(start + chunk_size, total_len)
        end = target_end

        if target_end < total_len:
            # Look backward up to 25% of chunk_size for a natural sentence/newline break
            search_floor = start + int(chunk_size * 0.75)
            window = cleaned[search_floor:target_end]
            matches = list(_SPLIT_BOUNDARY_RE.finditer(window))
            if matches:
                end = search_floor + matches[-1].end()

        segment = cleaned[start:end].strip()
        if segment:
            chunks.append(TextChunk(index=idx, text=segment, start_char=start, end_char=end))
            idx += 1

        if end >= total_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        start = next_start

    return chunks
