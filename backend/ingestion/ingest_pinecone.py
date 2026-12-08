"""Phase 6 ingestion: chunk + embed + upsert filing Markdown into Pinecone.

Orchestrates the Phase 4 semantic chunker and the Phase 6 vector store:

    data/markdown/{COMPANY_OR_TICKER}_{FISCAL_YEAR}.md
      → SemanticChunker.chunk_file()          (deterministic chunk_ids)
      → OllamaEmbedder.embed_batch()          (local Ollama, 768-dim, batched)
      → PineconeStore.upsert(...)             (idempotent, rich metadata)

Re-running ingestion re-upserts the same deterministic vector IDs, so it is
safe to run repeatedly. The module is import-safe: no network I/O or Pinecone
client construction happens at import time.

Note (documented guardrail deviation for Phase 6): this module calls the
``chunking`` and ``vectorstore`` layers together; normally only ``rag/`` and
``api/`` may call multiple layers. It is the Phase-6 ingestion entrypoint.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chunking.semantic_chunker import DEFAULT_INPUT_DIR, SemanticChunker, parse_entity_metadata
from vectorstore.ollama_embeddings import OllamaEmbedder
from vectorstore.pinecone_store import PineconeStore

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


@dataclass
class IngestSummary:
    """Result of one ingestion run over a directory of Markdown filings."""

    files: int = 0
    chunks: int = 0
    upserted: int = 0
    dry_run: bool = False
    failed: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": self.files,
            "chunks": self.chunks,
            "upserted": self.upserted,
            "dry_run": self.dry_run,
            "failed": self.failed,
        }


def discover_markdown_files(
    input_dir: str | Path, limit: int | None = None
) -> list[Path]:
    """Find eligible ``{COMPANY_OR_TICKER}_{FISCAL_YEAR}*.md`` files, sorted."""
    path = Path(input_dir)
    files = sorted(p for p in path.glob("*.md") if parse_entity_metadata(p) is not None)
    return files[:limit] if limit is not None else files


def ingest_markdown_files(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    store: PineconeStore | None = None,
    embedder: OllamaEmbedder | None = None,
    chunker: SemanticChunker | None = None,
    limit: int | None = None,
    dry_run: bool = False,
) -> IngestSummary:
    """Chunk, embed, and upsert every eligible Markdown file in ``input_dir``.

    With ``dry_run=True`` the files are chunked and embedded but nothing is
    sent to Pinecone (and no ``PineconeStore`` is constructed, so a dry run
    works without Pinecone credentials).
    """
    chunker = chunker or SemanticChunker()
    embedder = embedder or OllamaEmbedder()
    files = discover_markdown_files(input_dir, limit)
    summary = IngestSummary(dry_run=dry_run)

    if not files:
        logger.info("No eligible Markdown files found in '%s'.", input_dir)
        return summary

    if not dry_run and store is None:
        store = PineconeStore()

    for path in files:
        try:
            entity, chunks = chunker.chunk_file(path)
            summary.files += 1
            if not chunks:
                logger.warning("No chunks produced for '%s'; skipping.", path.name)
                continue

            vectors = embedder.embed_batch([c.text for c in chunks])
            summary.chunks += len(chunks)

            if dry_run:
                logger.info(
                    "[dry-run] would upsert %d chunk(s) for '%s' (%s FY%s).",
                    len(chunks),
                    path.name,
                    entity["ticker"],
                    entity["fiscal_year"],
                )
                continue

            upserted = store.upsert(vectors, chunks, source_file=path.name)  # type: ignore[union-attr]
            summary.upserted += upserted
        except Exception as err:  # noqa: BLE001 - keep the batch running
            logger.error("Failed to ingest '%s': %s", path.name, err)
            summary.failed.append({"file": str(path), "error": str(err)})

    logger.info(
        "Ingestion complete: %d file(s), %d chunk(s), %d upserted%s.",
        summary.files,
        summary.chunks,
        summary.upserted,
        " [dry-run]" if dry_run else "",
    )
    return summary


def main() -> None:
    """CLI entrypoint: ingest filing Markdown into Pinecone (Phase 6)."""
    parser = argparse.ArgumentParser(
        description="Chunk, embed (local Ollama), and upsert filing Markdown into Pinecone."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing {COMPANY_OR_TICKER}_{FISCAL_YEAR}.md files.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process at most N files.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chunk + embed but do not upsert (no Pinecone client is constructed).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify the Pinecone index (dimension check) and exit.",
    )
    args = parser.parse_args()

    if args.verify:
        store = PineconeStore()
        store.verify_index()
        print(json.dumps({"index": store.index_name, "verified": True}, indent=2))
        return

    summary = ingest_markdown_files(
        input_dir=args.input_dir, limit=args.limit, dry_run=args.dry_run
    )
    print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
