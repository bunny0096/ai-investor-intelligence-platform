"""Convert SEC 10-K PDF filings to clean Markdown (Phase 2).

Uses PyMuPDF to extract page text and emit one Markdown file per filing under
`data/markdown/`. This module is import-safe: it performs no I/O on import.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

DEFAULT_RAW_DIR = Path("data") / "raw_pdfs"
DEFAULT_OUT_DIR = Path("data") / "markdown"


def pdf_to_markdown(
    pdf_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Convert a single PDF filing to Markdown and return the output path."""
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    if output_path is None:
        output_path = DEFAULT_OUT_DIR / f"{pdf_path.stem}.md"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open(pdf_path)
    parts: list[str] = [f"# {pdf_path.stem}\n"]
    for page in doc:
        text = page.get_text("text").strip()
        if text:
            parts.append(f"<!-- page {page.number + 1} -->\n{text}\n")
    doc.close()

    output_path.write_text("\n".join(parts), encoding="utf-8")
    return output_path


def convert_directory(
    input_dir: str | Path = DEFAULT_RAW_DIR,
    output_dir: str | Path = DEFAULT_OUT_DIR,
) -> list[Path]:
    """Convert every PDF in `input_dir`. Idempotent: skips existing outputs."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    converted: list[Path] = []
    for pdf in sorted(input_dir.glob("*.pdf")):
        dest = output_dir / f"{pdf.stem}.md"
        if dest.exists() and dest.stat().st_size > 0:
            converted.append(dest)
            continue
        converted.append(pdf_to_markdown(pdf, dest))
    return converted


if __name__ == "__main__":
    for path in convert_directory():
        print(f"converted -> {path}")
