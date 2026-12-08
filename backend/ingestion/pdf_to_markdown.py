"""Convert SEC PDF filings to structured Markdown using pymupdf4llm (Phase 3).

Reads PDF filings from `data/raw_pdfs/` matching naming convention
`{COMPANY_OR_TICKER}_{FISCAL_YEAR}.pdf` and writes converted Markdown files
to `data/markdown/{COMPANY_OR_TICKER}_{FISCAL_YEAR}.md`.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import pymupdf4llm

# Load .env from repository root if python-dotenv is installed
try:
    from dotenv import load_dotenv

    repo_root = Path(__file__).resolve().parents[2]
    dotenv_file = repo_root / ".env"
    if dotenv_file.is_file():
        load_dotenv(dotenv_file)
    else:
        load_dotenv()
except ImportError:
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_RAW_DIR = Path("data") / "raw_pdfs"
DEFAULT_OUT_DIR = Path("data") / "markdown"


def parse_filename(pdf_path: str | Path) -> tuple[str, int]:
    """Parse PDF filename and return normalized (COMPANY_OR_TICKER, FISCAL_YEAR).

    Expected naming convention: {COMPANY_OR_TICKER}_{FISCAL_YEAR}.pdf
    - COMPANY_OR_TICKER: Uppercased string (e.g. APPLE, AAPL, TESLA)
    - FISCAL_YEAR: 4-digit integer (e.g. 2024)

    Raises:
        ValueError: If filename does not conform to convention.
    """
    path = Path(pdf_path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"File '{path.name}' is not a PDF file (expected .pdf extension)."
        )

    stem = path.stem
    if "_" not in stem:
        raise ValueError(
            f"Filename '{path.name}' does not match expected convention {{COMPANY_OR_TICKER}}_{{FISCAL_YEAR}}.pdf."
        )

    company_or_ticker, year_str = stem.rsplit("_", 1)
    if not (len(year_str) == 4 and year_str.isdigit()):
        raise ValueError(
            f"Filename '{path.name}' does not end with a 4-digit fiscal year (e.g. AAPL_2024.pdf)."
        )

    normalized_company = company_or_ticker.strip().upper()
    if not normalized_company:
        raise ValueError(
            f"Filename '{path.name}' is missing company/ticker component before fiscal year."
        )

    return normalized_company, int(year_str)


def extract_page_number(chunk: dict[str, Any] | Any, chunk_idx: int) -> int:
    """Extract 1-based page number from a pymupdf4llm page chunk safely.

    Handles both `page_number` (1-based or 0-based depending on layout/version)
    and `page` (0-based integer) in chunk metadata, falling back to chunk_idx + 1.
    """
    metadata: dict[str, Any] = {}
    if isinstance(chunk, dict):
        metadata = chunk.get("metadata", {}) or {}

    # Check 'page_number' first
    if "page_number" in metadata and metadata["page_number"] is not None:
        try:
            p_val = int(metadata["page_number"])
            if p_val == 0 and chunk_idx == 0:
                return 1
            elif p_val == chunk_idx:
                return p_val + 1
            elif p_val > 0:
                return p_val
            else:
                return p_val + 1
        except (ValueError, TypeError):
            pass

    # Check 'page' next (0-based integer)
    if "page" in metadata and metadata["page"] is not None:
        try:
            p_val = int(metadata["page"])
            return p_val + 1 if p_val >= 0 else 1
        except (ValueError, TypeError):
            pass

    return chunk_idx + 1


def pdf_to_markdown(
    pdf_path: str | Path,
    output_dir: str | Path | None = None,
    output_path: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Convert a single PDF filing to Markdown using pymupdf4llm.

    Args:
        pdf_path: Path to input PDF file.
        output_dir: Directory to store converted markdown file (defaults to data/markdown).
        output_path: Explicit path for output markdown file (overrides output_dir).
        force: If True, re-convert and overwrite existing output file.

    Returns:
        Path to generated Markdown file.

    Raises:
        FileNotFoundError: If pdf_path does not exist.
        ValueError: If filename is malformed.
        RuntimeError: If PDF conversion fails.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    company_or_ticker, fiscal_year = parse_filename(pdf_path)
    dest_filename = f"{company_or_ticker}_{fiscal_year}.md"

    if output_path is not None:
        dest_path = Path(output_path)
    else:
        out_directory = Path(output_dir) if output_dir else DEFAULT_OUT_DIR
        dest_path = out_directory / dest_filename

    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and dest_path.stat().st_size > 0 and not force:
        logger.info("Skipping existing Markdown output: %s", dest_path)
        return dest_path

    logger.info("Converting '%s' -> '%s'", pdf_path, dest_path)

    try:
        chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    except Exception as err:
        raise RuntimeError(f"Failed to convert PDF '{pdf_path.name}': {err}") from err

    markdown_parts: list[str] = []

    if isinstance(chunks, list):
        for idx, chunk in enumerate(chunks):
            page_num = extract_page_number(chunk, idx)
            text = (
                chunk.get("text", "").strip()
                if isinstance(chunk, dict)
                else str(chunk).strip()
            )
            markdown_parts.append(f"<!-- PAGE: {page_num} -->\n{text}")
    elif isinstance(chunks, str):
        markdown_parts.append(f"<!-- PAGE: 1 -->\n{chunks.strip()}")
    else:
        raise RuntimeError(
            f"Unexpected output type from pymupdf4llm.to_markdown: {type(chunks)}"
        )

    full_content = "\n\n".join(markdown_parts) + "\n"
    dest_path.write_text(full_content, encoding="utf-8")
    logger.info("Successfully wrote Markdown to '%s'", dest_path)

    return dest_path


def convert_directory(
    input_dir: str | Path = DEFAULT_RAW_DIR,
    output_dir: str | Path = DEFAULT_OUT_DIR,
    force: bool = False,
) -> dict[str, list[Path]]:
    """Convert all valid PDFs in input_dir to Markdown files in output_dir.

    Idempotent: skips existing outputs unless force=True.
    Validates filenames and logs descriptive errors for malformed or corrupt files
    without crashing batch mode.

    Returns:
        Dict summarizing results with keys: 'converted', 'skipped', 'failed'.
    """
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    summary: dict[str, list[Path]] = {
        "converted": [],
        "skipped": [],
        "failed": [],
    }

    if not input_path.exists():
        logger.warning("Input directory does not exist: %s", input_path)
        return summary

    pdf_files = sorted(input_path.glob("*.pdf")) + sorted(input_path.glob("*.PDF"))
    pdf_files = sorted(list({p.resolve(): p for p in pdf_files}.values()))

    if not pdf_files:
        logger.info("No PDF files found in '%s'", input_path)
        return summary

    logger.info("Found %d PDF file(s) in '%s'", len(pdf_files), input_path)

    for pdf_file in pdf_files:
        try:
            parse_filename(pdf_file)
        except ValueError as err:
            logger.warning("Skipping malformed filename '%s': %s", pdf_file.name, err)
            summary["failed"].append(pdf_file)
            continue

        try:
            company, year = parse_filename(pdf_file)
            expected_out = output_path / f"{company}_{year}.md"
            was_existing = expected_out.exists() and expected_out.stat().st_size > 0

            res_path = pdf_to_markdown(
                pdf_file, output_dir=output_path, force=force
            )
            if was_existing and not force:
                summary["skipped"].append(res_path)
            else:
                summary["converted"].append(res_path)
        except Exception as err:
            logger.error("Error converting '%s': %s", pdf_file.name, err)
            summary["failed"].append(pdf_file)

    logger.info(
        "Ingestion summary: %d converted, %d skipped, %d failed",
        len(summary["converted"]),
        len(summary["skipped"]),
        len(summary["failed"]),
    )

    return summary


def main() -> None:
    """CLI entrypoint for pdf_to_markdown conversion."""
    parser = argparse.ArgumentParser(
        description="Convert SEC PDF filings in raw_pdfs directory to Markdown files."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Directory containing raw PDF filings (default: data/raw_pdfs)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory to write Markdown files (default: data/markdown)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-conversion of existing Markdown files",
    )

    args = parser.parse_args()
    convert_directory(
        input_dir=args.raw_dir,
        output_dir=args.output_dir,
        force=args.force,
    )


if __name__ == "__main__":
    main()
