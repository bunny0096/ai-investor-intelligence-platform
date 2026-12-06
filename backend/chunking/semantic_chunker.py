"""Semantic chunking of filing Markdown (Phase 4).

Splits filing text into topic-coherent chunks by following Markdown section
boundaries, then windows each section to a target size with overlap. Each
chunk carries a stable id and metadata so it can be embedded and stored in
Pinecone.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_SECTION_SPLIT = re.compile(r"(?m)^(?=#{1,4} )")


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


def _stable_id(text: str, ticker: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    return f"{ticker}-{digest}"


def _windows(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(size - overlap, 1)
    out: list[str] = []
    start = 0
    while start < len(text):
        out.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return out


class SemanticChunker:
    """Produce embedding-ready chunks from filing Markdown."""

    def __init__(self, max_chars: int = 1500, overlap: int = 200) -> None:
        self.max_chars = max_chars
        self.overlap = overlap

    def chunk(self, text: str, metadata: dict | None = None) -> list[Chunk]:
        metadata = metadata or {}
        ticker = str(metadata.get("ticker", "doc"))
        chunks: list[Chunk] = []
        for section in (p.strip() for p in _SECTION_SPLIT.split(text)):
            if not section:
                continue
            for window in _windows(section, self.max_chars, self.overlap):
                chunks.append(
                    Chunk(
                        id=_stable_id(window, ticker),
                        text=window,
                        metadata={**metadata, "chunk_chars": len(window)},
                    )
                )
        return chunks
