#!/usr/bin/env python3
"""Phase 8 CLI: Ingest Phase 7 KPI JSON files into Azure SQL Database.

Usage:
    python -m database.ingest_kpis_sql [options]

Options:
    --ticker TICKER         Filter by ticker (repeatable)
    --fiscal-year YEAR      Filter by fiscal year
    --input-dir DIR         Input directory with *_kpis.json files (default: data/extracted_kpis)
    --init-schema           Run ensure_schema() before ingestion
    --dry-run               Parse/validate JSON and print upsert plan without DB connection
    --log-level LEVEL       Logging level (default: INFO)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from database.azure_sql import AzureSQL

logger = logging.getLogger(__name__)


@dataclass
class IngestSummary:
    files: int = 0
    rows_upserted: int = 0
    skipped: int = 0
    failed: int = 0
    failed_files: list[dict[str, Any]] = None

    def __post_init__(self):
        if self.failed_files is None:
            self.failed_files = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "files": self.files,
            "rows_upserted": self.rows_upserted,
            "skipped": self.skipped,
            "failed": self.failed,
            "failed_files": self.failed_files,
        }


def parse_fiscal_year_from_period(period: str | None) -> int | None:
    """Extract fiscal year from period string like 'FY2024'."""
    if not period or not period.startswith("FY"):
        return None
    try:
        return int(period[2:])
    except ValueError:
        return None


def read_kpi_json(path: Path) -> dict[str, Any] | None:
    """Read and validate a Phase 7 KPI JSON file."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        # Basic validation
        if not isinstance(data.get("kpis"), list):
            logger.error(f"Invalid JSON structure in {path}: missing 'kpis' list")
            return None
        return data
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error in {path}: {e}")
        return None
    except Exception as e:
        logger.error(f"Error reading {path}: {e}")
        return None


def enrich_kpi_record(kpi: dict[str, Any], top_level: dict[str, Any]) -> dict[str, Any]:
    """Enrich a KPI record with top-level metadata and derive missing fields."""
    enriched = dict(kpi)

    # Ensure ticker and fiscal_year from top-level or period
    if "ticker" not in enriched:
        enriched["ticker"] = top_level.get("ticker", "UNKNOWN")
    if "fiscal_year" not in enriched:
        enriched["fiscal_year"] = top_level.get("fiscal_year")
    if "fiscal_year" not in enriched and "period" in enriched:
        enriched["fiscal_year"] = parse_fiscal_year_from_period(enriched["period"])

    # Ensure currency and derived defaults
    if "currency" not in enriched:
        enriched["currency"] = "USD"
    if "derived" not in enriched:
        enriched["derived"] = False

    # Ensure citations_json is serialized
    if "citations" in enriched and "citations_json" not in enriched:
        enriched["citations_json"] = enriched.pop("citations")
    if "citations_json" in enriched and isinstance(enriched["citations_json"], list):
        enriched["citations_json"] = json.dumps(enriched["citations_json"])

    return enriched


def ingest_json_files(
    input_dir: Path,
    tickers: list[str] | None = None,
    fiscal_year: int | None = None,
    dry_run: bool = False,
    init_schema: bool = False,
) -> IngestSummary:
    """Ingest all *_kpis.json files from input_dir into Azure SQL."""
    if not input_dir.is_dir():
        logger.error(f"Input directory does not exist: {input_dir}")
        return IngestSummary(failed=1, failed_files=[{"file": str(input_dir), "error": "directory not found"}])

    json_files = sorted(input_dir.glob("*_kpis.json"))
    if not json_files:
        logger.info(f"No *_kpis.json files found in {input_dir}")
        return IngestSummary()

    if dry_run:
        logger.info(f"[dry-run] Would process {len(json_files)} files from {input_dir}")
    else:
        logger.info(f"Processing {len(json_files)} files from {input_dir}")

    summary = IngestSummary()
    db = AzureSQL() if not dry_run else None

    if not dry_run and init_schema:
        logger.info("Initializing schema...")
        db.ensure_schema()

    for json_file in json_files:
        summary.files += 1

        # Filter by ticker/fiscal_year from filename if specified
        if tickers or fiscal_year is not None:
            try:
                # Parse ticker and fiscal_year from filename like TSLA_2024_kpis.json
                parts = json_file.stem.split("_")
                if len(parts) >= 2:
                    file_ticker = parts[0].upper()
                    file_fy = int(parts[1]) if parts[1].isdigit() else None
                    if tickers and file_ticker not in tickers:
                        logger.debug(f"Skipping {json_file.name} (ticker {file_ticker} not in {tickers})")
                        summary.skipped += 1
                        continue
                    if fiscal_year is not None and file_fy != fiscal_year:
                        logger.debug(f"Skipping {json_file.name} (fiscal year {file_fy} != {fiscal_year})")
                        summary.skipped += 1
                        continue
            except (ValueError, IndexError):
                pass  # Fall back to parsing from JSON content

        data = read_kpi_json(json_file)
        if data is None:
            summary.failed += 1
            summary.failed_files.append({"file": str(json_file), "error": "JSON read/parse failed"})
            continue

        # Parse top-level metadata
        top_level = {
            "ticker": data.get("ticker"),
            "fiscal_year": data.get("fiscal_year"),
            "period": data.get("period"),
        }

        # Enrich each KPI
        kpis = []
        for kpi in data["kpis"]:
            enriched = enrich_kpi_record(kpi, top_level)
            kpis.append(enriched)

        if dry_run:
            logger.info(f"[dry-run] {json_file.name}: {len(kpis)} KPIs would be upserted")
            summary.rows_upserted += len(kpis)
            continue

        # Real ingestion
        try:
            rows = db.upsert_kpis(kpis)
            summary.rows_upserted += rows
            logger.info(f"Upserted {rows} KPIs from {json_file.name}")
        except Exception as e:
            logger.error(f"Failed to upsert {json_file.name}: {e}")
            summary.failed += 1
            summary.failed_files.append({"file": str(json_file), "error": str(e)})

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ingest Phase 7 KPI JSON files into Azure SQL Database (Phase 8)."
    )
    parser.add_argument(
        "--ticker", action="append", default=None, help="Ticker to ingest (repeatable)."
    )
    parser.add_argument("--fiscal-year", type=int, default=None, help="Fiscal year filter.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data") / "extracted_kpis",
        help="Input directory with *_kpis.json files.",
    )
    parser.add_argument(
        "--init-schema",
        action="store_true",
        help="Run ensure_schema() before ingestion.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse/validate JSON and print upsert plan without DB connection.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Logging level.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    summary = ingest_json_files(
        input_dir=args.input_dir,
        tickers=args.ticker,
        fiscal_year=args.fiscal_year,
        dry_run=args.dry_run,
        init_schema=args.init_schema,
    )

    print(json.dumps(summary.to_dict(), indent=2))

    if summary.failed > 0:
        logger.error(f"Ingestion completed with {summary.failed} failures")
        sys.exit(1)
    else:
        logger.info("Ingestion completed successfully")


if __name__ == "__main__":
    main()