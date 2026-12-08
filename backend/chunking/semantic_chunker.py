"""Semantic chunking of filing Markdown (Phase 4).

Reads structured Markdown produced by Phase 3 from ``data/markdown/``
(``{COMPANY_OR_TICKER}_{FISCAL_YEAR}.md`` and, when present,
``{TICKER}_{FISCAL_YEAR}_10K.md``) and splits it into topic-coherent chunks
using Ollama embeddings (``OllamaEmbeddings``) with a cosine-distance
threshold, preserving:

* ``<!-- PAGE: X -->`` markers -> an accurate 1-based ``page_number`` per chunk
* Markdown headings (``#``..``######``) -> the active ``section`` per chunk
* Markdown table blocks -> kept intact (never split mid-table)

Each chunk record carries a deterministic ``chunk_id`` (SHA-256 over
``(ticker, fiscal_year, chunk_index, section, page_number)``) so downstream
Pinecone upserts (Phase 6) are idempotent.

Note on LangChain: the classic ``SemanticChunker`` class was removed from
``langchain-text-splitters`` in LangChain 1.x. This module implements the same
embedding-based, cosine-threshold algorithm directly so it is deterministic,
table/page/section aware, and needs no version-pinned dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

# Load repo-root .env (if present) so OLLAMA_* vars resolve regardless of CWD.
try:
    from dotenv import load_dotenv

    _REPO_ROOT = Path(__file__).resolve().parents[2]
    if (_REPO_ROOT / ".env").is_file():
        load_dotenv(_REPO_ROOT / ".env")
    else:
        load_dotenv()
except ImportError:  # pragma: no cover - dotenv is optional
    pass

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

DEFAULT_INPUT_DIR = Path("data") / "markdown"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"

# ``{COMPANY_OR_TICKER}_{FISCAL_YEAR}.md`` and ``{TICKER}_{FISCAL_YEAR}_10K.md``
_FILENAME_RE = re.compile(
    r"^(?P<name>.+)_(?P<year>\d{4})(?P<suffix>_10K)?\.md$", re.IGNORECASE
)
_PAGE_MARKER_RE = re.compile(r"<!--\s*PAGE:\s*(\d+)\s*-->", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(?P<title>.*\S)\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

# Canonical entity normalization for well-known filers. Keys are the uppercase
# filename prefix; a value is (company, ticker).
_ENTITY_MAP: dict[str, tuple[str, str]] = {
    "APPLE": ("Apple", "AAPL"),
    "AAPL": ("Apple", "AAPL"),
    "TESLA": ("Tesla", "TSLA"),
    "TSLA": ("Tesla", "TSLA"),
    "MICROSOFT": ("Microsoft", "MSFT"),
    "MSFT": ("Microsoft", "MSFT"),
}


@dataclass
class Chunk:
    """A single semantic chunk record with deterministic identity + metadata."""

    chunk_id: str
    company: str
    ticker: str
    fiscal_year: int
    section: str
    page_number: int
    text: str
    chunk_index: int = 0

    def as_record(self) -> dict[str, Any]:
        """Return the chunk as a plain dict (the required record shape)."""
        return asdict(self)


@dataclass
class ChunkSummary:
    """Aggregated result of chunking one or more Markdown files."""

    files: int = 0
    chunks: int = 0
    embedding_dimension: int | None = None
    used_embeddings: bool = False
    per_file: list[dict[str, Any]] = field(default_factory=list)


def parse_entity_metadata(filename: str | Path) -> dict[str, Any] | None:
    """Normalize company/ticker/fiscal-year metadata from a Markdown filename.

    Returns ``None`` when the filename does not match the expected convention.
    """
    match = _FILENAME_RE.match(Path(filename).name)
    if not match:
        return None

    raw_prefix = match.group("name").strip()
    year = int(match.group("year"))
    prefix = raw_prefix.upper()

    if prefix in _ENTITY_MAP:
        company, ticker = _ENTITY_MAP[prefix]
    else:
        # Fallback: uppercase ticker, title-cased company.
        ticker = prefix
        company = raw_prefix.replace("_", " ").title()

    return {
        "company": company,
        "ticker": ticker,
        "fiscal_year": year,
        "prefix": raw_prefix,
        "matched": prefix in _ENTITY_MAP,
    }


def _sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping the original ordering."""
    parts = _SENTENCE_SPLIT_RE.split(text.strip())
    return [p.strip() for p in parts if p.strip()]


def _normalize_title(title: str) -> str:
    """Strip Markdown emphasis/heading markers from a section title.

    ``'**FORM 10-K**'`` -> ``'FORM 10-K'``. Only leading/trailing emphasis
    markers are removed so interior characters are preserved.
    """
    cleaned = title.strip().strip("*_`~").strip()
    return cleaned or title.strip()


def _parse_blocks(text: str) -> list[dict[str, Any]]:
    """Parse Markdown into ordered blocks, tagging each with page + section.

    A block is either an atomic Markdown table or a run of consecutive prose
    lines. Page markers and headings update the active ``page`` / ``section``
    context and force block boundaries so a chunk never straddles a table.
    """
    blocks: list[dict[str, Any]] = []
    page = 1
    section = ""
    buf: list[str] = []
    buf_page = page
    buf_section = section
    buf_table = False

    def flush() -> None:
        nonlocal buf, buf_table
        body = "".join(buf).strip()
        if body:
            blocks.append(
                {
                    "text": body,
                    "page": buf_page,
                    "section": buf_section,
                    "table": buf_table,
                }
            )
        buf = []
        buf_table = False

    for raw_line in text.splitlines():
        line = raw_line
        stripped = line.strip()

        marker = _PAGE_MARKER_RE.match(stripped)
        if marker:
            flush()
            page = int(marker.group(1))
            buf_page = page
            continue

        heading = _HEADING_RE.match(stripped)
        if heading:
            flush()
            section = _normalize_title(heading.group("title"))
            buf_page = page
            buf_section = section
            buf = [line + "\n"]
            continue

        if _TABLE_ROW_RE.match(line):
            if not buf_table:
                flush()
                buf_table = True
                buf_page = page
                buf_section = section
            buf.append(line + "\n")
            continue

        # Prose line.
        if buf_table:
            flush()
        buf.append(line + "\n")

    flush()
    return blocks


def _normalize_vector(vec: Sequence[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype="float64")
    norm = float(np.linalg.norm(arr))
    return arr / norm if norm > 0 else arr


def _semantic_groups(
    sentences: list[str],
    embeddings: list[list[float]],
    cosine_threshold: float,
    max_sentences: int,
) -> list[list[int]]:
    """Group sentences into chunks using accumulated-cosine distance.

    Mirrors the classic LangChain ``SemanticChunker``: walk sentences, keep a
    running chunk centroid, and start a new chunk when the cosine distance to
    the candidate (chunk + next sentence) exceeds ``cosine_threshold`` or the
    chunk reaches ``max_sentences``.
    """
    groups: list[list[int]] = []
    current: list[int] = []
    centroid: np.ndarray | None = None

    for idx, sentence in enumerate(sentences):
        vec = _normalize_vector(embeddings[idx])
        if not current:
            current = [idx]
            centroid = vec
            continue

        candidate = centroid * len(current) + vec  # un-normalized sum
        candidate = _normalize_vector(candidate)
        distance = 1.0 - float(np.dot(candidate, centroid))

        if distance > cosine_threshold or len(current) >= max_sentences:
            groups.append(current)
            current = [idx]
            centroid = vec
        else:
            current.append(idx)
            centroid = candidate

    if current:
        groups.append(current)
    return groups


def _window_groups(sentences: list[str], max_sentences: int) -> list[list[int]]:
    """Deterministic fallback grouping when embeddings are unavailable."""
    groups: list[list[int]] = []
    for start in range(0, len(sentences), max_sentences):
        groups.append(list(range(start, min(start + max_sentences, len(sentences)))))
    return groups


# Sentinel distinguishing "embedder omitted" (default Ollama builder) from an
# explicit ``embedder=None`` (deterministic windowed chunking, no Ollama calls).
_UNSET = object()


class SemanticChunker:
    """Embedding-based semantic chunker for filing Markdown.

    The chunker is import-safe: it performs no I/O on construction. Ollama is
    only contacted when :meth:`chunk_markdown` is called (or when the embedder
    is probed), so the module can be unit-tested with fakes.

    ``embedder`` semantics:

    * omitted (default) - an ``OllamaEmbeddings`` client is built (degrades to
      windowed chunking if Ollama is unreachable).
    * an embedder object - used as-is (``embed_documents`` / ``embed_query``).
    * explicit ``None`` - embeddings are disabled: fast, deterministic
      windowed chunking with no Ollama calls.
    """

    def __init__(
        self,
        embedder: Any | None = _UNSET,
        cosine_threshold: float = 0.7,
        max_sentences: int = 12,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.cosine_threshold = cosine_threshold
        self.max_sentences = max_sentences
        if embedder is _UNSET:
            self._embedder = _build_ollama_embedder(
                base_url or _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
                model or _env("OLLAMA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
            )
        else:
            self._embedder = embedder
        self.base_url = base_url or _env("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL)
        self.model = model or _env("OLLAMA_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)

    # -- embedding helpers -------------------------------------------------
    def _embed_batch(self, texts: list[str]) -> list[list[float]] | None:
        if not texts:
            return []
        if self._embedder is None:
            return None
        try:
            vectors = self._embedder.embed_documents(texts)
            return [list(v) for v in vectors]
        except Exception as err:  # noqa: BLE001 - degrade to windowed chunking
            logger.warning(
                "Embedding unavailable (%s); falling back to windowed chunking.", err
            )
            return None

    def embedding_dimension(self) -> int | None:
        """Probe the embedder and return the vector dimension, else ``None``."""
        if self._embedder is None:
            return None
        try:
            return len(self._embedder.embed_query("dimension probe"))
        except Exception:  # noqa: BLE001
            return None

    # -- public API --------------------------------------------------------
    def chunk_markdown(
        self,
        text: str,
        *,
        company: str,
        ticker: str,
        fiscal_year: int,
        file_label: str = "",
    ) -> list[Chunk]:
        """Chunk a filing's Markdown text into deterministic records."""
        blocks = _parse_blocks(text)

        # Collect prose sentences (tables are kept whole, not split).
        flat_texts: list[str] = []
        block_sentences: list[list[str]] = []
        block_sentence_offsets: list[tuple[int, int]] = []
        for block in blocks:
            if block["table"]:
                block_sentences.append([])
                block_sentence_offsets.append((0, 0))
                continue
            sentences = _sentences(block["text"])
            start = len(flat_texts)
            flat_texts.extend(sentences)
            block_sentences.append(sentences)
            block_sentence_offsets.append((start, start + len(sentences)))

        embeddings = self._embed_batch(flat_texts)
        used_embeddings = embeddings is not None

        chunks: list[Chunk] = []
        for block, sentences, (start, end) in zip(
            blocks, block_sentences, block_sentence_offsets
        ):
            page_number = int(block["page"])
            section = str(block["section"])

            if block["table"]:
                self._emit(chunks, company, ticker, fiscal_year, section, page_number, block["text"])
                continue

            if not sentences:
                continue

            if used_embeddings:
                block_embs = embeddings[start:end]  # type: ignore[index]
                groups = _semantic_groups(sentences, block_embs, self.cosine_threshold, self.max_sentences)
            else:
                groups = _window_groups(sentences, self.max_sentences)

            for group in groups:
                chunk_text = " ".join(sentences[i] for i in group).strip()
                if not chunk_text:
                    continue
                self._emit(chunks, company, ticker, fiscal_year, section, page_number, chunk_text)

        return chunks

    def chunk_file(self, path: str | Path) -> tuple[dict[str, Any], list[Chunk]]:
        """Parse entity metadata from ``path`` and chunk its contents."""
        path = Path(path)
        entity = parse_entity_metadata(path)
        if entity is None:
            raise ValueError(
                f"Filename '{path.name}' does not match the "
                "{COMPANY_OR_TICKER}_{FISCAL_YEAR}.md convention."
            )
        text = path.read_text(encoding="utf-8")
        chunks = self.chunk_markdown(
            text,
            company=entity["company"],
            ticker=entity["ticker"],
            fiscal_year=entity["fiscal_year"],
            file_label=path.name,
        )
        return entity, chunks

    def _emit(
        self,
        chunks: list[Chunk],
        company: str,
        ticker: str,
        fiscal_year: int,
        section: str,
        page_number: int,
        text: str,
    ) -> None:
        index = len(chunks)
        chunk_id = _chunk_id(ticker, fiscal_year, index, section, page_number)
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                company=company,
                ticker=ticker,
                fiscal_year=fiscal_year,
                section=section,
                page_number=page_number,
                text=text,
                chunk_index=index,
            )
        )


def _chunk_id(
    ticker: str,
    fiscal_year: int,
    chunk_index: int,
    section: str,
    page_number: int,
) -> str:
    """Deterministic SHA-256 chunk identity for idempotent upserts."""
    canonical = "|".join(
        [
            ticker,
            str(fiscal_year),
            str(chunk_index),
            section,
            str(page_number),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _build_ollama_embedder(base_url: str, model: str) -> Any:
    """Return an ``OllamaEmbeddings`` instance, or ``None`` if unavailable."""
    try:
        from langchain_ollama import OllamaEmbeddings

        return OllamaEmbeddings(model=model, base_url=base_url)
    except Exception as err:  # noqa: BLE001
        logger.warning("Could not build Ollama embeddings (%s).", err)
        return None


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value else default


def chunk_directory(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    chunker: SemanticChunker | None = None,
    limit: int | None = None,
) -> ChunkSummary:
    """Chunk every matching Markdown file in ``input_dir``."""
    input_path = Path(input_dir)
    chunker = chunker or SemanticChunker()
    summary = ChunkSummary()

    files = sorted(
        p for p in input_path.glob("*.md") if parse_entity_metadata(p) is not None
    )
    if limit is not None:
        files = files[:limit]

    if not files:
        logger.info("No eligible Markdown files found in '%s'", input_path)
        return summary

    summary.embedding_dimension = chunker.embedding_dimension()

    for path in files:
        try:
            entity, chunks = chunker.chunk_file(path)
        except Exception as err:  # noqa: BLE001 - keep the batch running
            logger.error("Failed to chunk '%s': %s", path.name, err)
            summary.per_file.append({"file": path.name, "error": str(err)})
            continue
        summary.files += 1
        summary.chunks += len(chunks)
        summary.per_file.append(
            {
                "file": path.name,
                "ticker": entity["ticker"],
                "company": entity["company"],
                "fiscal_year": entity["fiscal_year"],
                "chunks": len(chunks),
            }
        )

    summary.used_embeddings = summary.embedding_dimension is not None
    return summary


def _preview(chunk: Chunk, max_chars: int = 160) -> dict[str, Any]:
    record = chunk.as_record()
    text = record["text"]
    record["text"] = (text[:max_chars] + "…") if len(text) > max_chars else text
    return record


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Semantically chunk filing Markdown with Ollama embeddings (Phase 4)."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing {COMPANY_OR_TICKER}_{FISCAL_YEAR}.md files.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        default=None,
        help="Process a single Markdown file (overrides --input-dir).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N Markdown files.",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=3,
        help="Print up to N sample chunk records to stdout.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.7,
        help="Cosine-distance threshold for semantic splits.",
    )
    parser.add_argument(
        "--max-sentences",
        type=int,
        default=12,
        help="Maximum sentences per chunk.",
    )
    args = parser.parse_args()

    chunker = SemanticChunker(
        cosine_threshold=args.threshold, max_sentences=args.max_sentences
    )

    if args.file is not None:
        entity, chunks = chunker.chunk_file(args.file)
        summary = ChunkSummary(
            files=1,
            chunks=len(chunks),
            embedding_dimension=chunker.embedding_dimension(),
            used_embeddings=chunker.embedding_dimension() is not None,
            per_file=[
                {
                    "file": args.file.name,
                    "ticker": entity["ticker"],
                    "company": entity["company"],
                    "fiscal_year": entity["fiscal_year"],
                    "chunks": len(chunks),
                }
            ],
        )
        sample = chunks
    else:
        summary = chunk_directory(args.input_dir, chunker, limit=args.limit)
        # Re-derive a small sample from the first file for --preview.
        sample = []
        first = args.input_dir
        for path in sorted(first.glob("*.md")):
            if parse_entity_metadata(path):
                try:
                    _, sample = chunker.chunk_file(path)
                except Exception:  # noqa: BLE001
                    sample = []
                break

    print(
        json.dumps(
            {
                "files": summary.files,
                "chunks": summary.chunks,
                "embedding_dimension": summary.embedding_dimension,
                "used_embeddings": summary.used_embeddings,
                "embedding_model": chunker.model,
                "ollama_base_url": chunker.base_url,
                "per_file": summary.per_file,
            },
            indent=2,
        )
    )

    if args.preview and sample:
        print("\nSample chunks:")
        for chunk in sample[: args.preview]:
            print(json.dumps(_preview(chunk), indent=2))


if __name__ == "__main__":
    main()
