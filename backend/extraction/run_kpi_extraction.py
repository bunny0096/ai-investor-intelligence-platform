"""Phase 7 orchestrator: discover filing targets and run KPI extraction.

    data/markdown/{COMPANY_OR_TICKER}_{FISCAL_YEAR}.md
      → discover_targets()                 (ticker, fiscal_year) pairs
      → KPIExtractor.extract_for_filing()   (markdown or pinecone context)
      → data/extracted_kpis/{TICKER}_{YEAR}_kpis.json   (Phase-8 hand-off)

Documented guardrail deviation for Phase 7: this orchestrator module calls
the ``chunking`` and ``extraction`` layers together (normally only ``rag/``
and ``api/`` may call multiple layers), mirroring Phase 6's ``ingest_pinecone``
entrypoint. The module is import-safe: no LLM/Pinecone clients are built at
import time.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from chunking.semantic_chunker import parse_entity_metadata
from extraction.kpi_extractor import (
    DEFAULT_TOP_CHUNKS,
    KPIExtractionResult,
    KPIExtractor,
    locate_markdown,
    select_chunks,
)

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _data_dir(name: str) -> Path:
    """CWD-relative ``data/<name>`` when present, else the repo-root copy.

    The CLI is documented to run from ``backend/`` (``python -m
    extraction.run_kpi_extraction``) while the data tree lives at the repo
    root.
    """
    cwd_path = Path("data") / name
    if cwd_path.is_dir():
        return cwd_path
    return Path(__file__).resolve().parents[2] / "data" / name


DEFAULT_INPUT_DIR = _data_dir("markdown")
DEFAULT_OUT_DIR = _data_dir("extracted_kpis")
SPEC_TICKERS = ("TSLA", "AAPL", "MSFT")


@dataclass
class ExtractionSummary:
    """Result of one KPI extraction run over discovered targets."""

    targets: int = 0
    succeeded: int = 0
    dry_run: bool = False
    source: str = "markdown"
    written: list[str] = field(default_factory=list)
    per_target: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    results: list[KPIExtractionResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "targets": self.targets,
            "succeeded": self.succeeded,
            "dry_run": self.dry_run,
            "source": self.source,
            "written": self.written,
            "per_target": self.per_target,
            "failed": self.failed,
        }


def discover_targets(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    tickers: list[str] | None = None,
    fiscal_year: int | None = None,
) -> list[tuple[str, int]]:
    """Discover ``(ticker, fiscal_year)`` targets from Markdown filenames.

    Without an explicit ticker list, targets are restricted to the spec
    tickers (TSLA/AAPL/MSFT) when present, and fall back to every ingested
    target otherwise.
    """
    directory = Path(input_dir)
    pairs: set[tuple[str, int]] = set()
    if directory.is_dir():
        for path in sorted(directory.glob("*.md")):
            meta = parse_entity_metadata(path)
            if meta:
                pairs.add((str(meta["ticker"]).upper(), int(meta["fiscal_year"])))
    ordered = sorted(pairs)
    if tickers:
        wanted = {str(t).upper() for t in tickers}
        ordered = [pair for pair in ordered if pair[0] in wanted]
    else:
        spec = [pair for pair in ordered if pair[0] in SPEC_TICKERS]
        if spec:
            ordered = spec
    if fiscal_year is not None:
        ordered = [pair for pair in ordered if pair[1] == int(fiscal_year)]
    return ordered


def run_extraction(
    tickers: list[str] | None,
    fiscal_year: int | None = None,
    *,
    source: str = "markdown",
    dry_run: bool = False,
    out_dir: str | Path = DEFAULT_OUT_DIR,
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    top_chunks: int = DEFAULT_TOP_CHUNKS,
    limit: int | None = None,
    write: bool = True,
    llm: Any | None = None,
    store: Any | None = None,
    chunker: Any | None = None,
) -> ExtractionSummary:
    """Run KPI extraction for every discovered target.

    With ``dry_run=True`` the targets are resolved and (markdown mode) the
    filings are chunked and pre-filtered so context sizes are reported, but
    no LLM calls are made and nothing is written. Failures are isolated per
    target, matching ``ingest_pinecone``'s summary pattern.
    """
    targets = discover_targets(input_dir, tickers, fiscal_year)
    if limit is not None:
        targets = targets[:limit]
    summary = ExtractionSummary(targets=len(targets), dry_run=dry_run, source=source)
    if not targets:
        logger.info("No extraction targets found in '%s'.", input_dir)
        return summary

    if dry_run:
        for ticker, fy in targets:
            entry: dict[str, Any] = {"ticker": ticker, "fiscal_year": fy}
            if source == "markdown":
                path = locate_markdown(ticker, fy, input_dir)
                if path is None:
                    entry["error"] = "markdown filing not found"
                    summary.failed.append(entry)
                    continue
                if chunker is None:
                    from chunking.semantic_chunker import SemanticChunker

                    chunker = SemanticChunker(embedder=None)
                _entity, chunks = chunker.chunk_file(path)
                entry["file"] = path.name
                entry["chunks_total"] = len(chunks)
                entry["chunks_selected"] = len(select_chunks(chunks, top_chunks))
            summary.per_target.append(entry)
        logger.info(
            "[dry-run] resolved %d target(s); no LLM calls, nothing written.",
            summary.targets,
        )
        return summary

    extractor = KPIExtractor(llm=llm)
    out_path = Path(out_dir)
    for ticker, fy in targets:
        result = extractor.extract_for_filing(
            ticker,
            fy,
            source=source,
            store=store,
            chunker=chunker,
            top_chunks=top_chunks,
            input_dir=Path(input_dir),
        )
        summary.results.append(result)
        entry = {
            "ticker": ticker,
            "fiscal_year": fy,
            "kpis": len(result.kpis),
            "kpis_present": sum(1 for kpi in result.kpis if kpi.value is not None),
            "error": result.error,
        }
        summary.per_target.append(entry)
        if result.error is not None:
            summary.failed.append(entry)
            continue
        if write:
            path = out_path / f"{ticker}_{fy}_kpis.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")
            summary.written.append(str(path))
        summary.succeeded += 1
    logger.info(
        "Extraction complete: %d target(s), %d succeeded, %d failed%s.",
        summary.targets,
        summary.succeeded,
        len(summary.failed),
        " [dry-run]" if dry_run else "",
    )
    return summary


def main() -> None:
    """CLI entrypoint: extract structured KPIs from ingested filings (Phase 7)."""
    parser = argparse.ArgumentParser(
        description="Extract structured financial KPIs from ingested filings with local Ollama."
    )
    parser.add_argument(
        "--ticker", action="append", default=None, help="Ticker to extract (repeatable)."
    )
    parser.add_argument("--fiscal-year", type=int, default=None, help="Fiscal year filter.")
    parser.add_argument(
        "--source",
        choices=("markdown", "pinecone"),
        default="markdown",
        help="Extraction context source (default: markdown).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve targets and pre-filter chunks; no LLM calls, nothing written.",
    )
    parser.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        help="Print the combined results to stdout instead of writing files.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory for JSON results."
    )
    parser.add_argument(
        "--input-dir", type=Path, default=DEFAULT_INPUT_DIR, help="Markdown input directory."
    )
    parser.add_argument(
        "--top-chunks",
        type=int,
        default=DEFAULT_TOP_CHUNKS,
        help="Maximum pre-filtered chunks fed to the model.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Process at most N targets.")
    args = parser.parse_args()

    summary = run_extraction(
        args.ticker,
        args.fiscal_year,
        source=args.source,
        dry_run=args.dry_run,
        out_dir=args.out_dir,
        input_dir=args.input_dir,
        top_chunks=args.top_chunks,
        limit=args.limit,
        write=not args.json_output,
    )
    if args.json_output:
        print(
            json.dumps(
                {"summary": summary.to_dict(), "results": [r.to_dict() for r in summary.results]},
                indent=2,
            )
        )
    else:
        print(json.dumps(summary.to_dict(), indent=2))


if __name__ == "__main__":
    main()
