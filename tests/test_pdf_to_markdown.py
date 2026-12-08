"""Unit and smoke tests for backend.ingestion.pdf_to_markdown (Phase 3)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pymupdf
import pytest

from backend.ingestion.pdf_to_markdown import (
    convert_directory,
    extract_page_number,
    parse_filename,
    pdf_to_markdown,
)


class TestFilenameParsing:
    def test_parse_filename_valid(self):
        assert parse_filename("APPLE_2024.pdf") == ("APPLE", 2024)
        assert parse_filename("apple_2024.PDF") == ("APPLE", 2024)
        assert parse_filename("aapl_2024.pdf") == ("AAPL", 2024)
        assert parse_filename("TESLA_2024.pdf") == ("TESLA", 2024)
        assert parse_filename("MICROSOFT_CORP_2024.pdf") == ("MICROSOFT_CORP", 2024)

    def test_parse_filename_invalid(self):
        with pytest.raises(ValueError, match="not a PDF"):
            parse_filename("AAPL_2024.txt")

        with pytest.raises(ValueError, match="does not match expected convention"):
            parse_filename("invalid.pdf")

        with pytest.raises(ValueError, match="4-digit fiscal year"):
            parse_filename("AAPL_202.pdf")

        with pytest.raises(ValueError, match="missing company/ticker"):
            parse_filename("_2024.pdf")


class TestPageNumberExtraction:
    def test_extract_page_number(self):
        assert extract_page_number({"metadata": {"page_number": 1}}, 0) == 1
        assert extract_page_number({"metadata": {"page_number": 2}}, 1) == 2
        assert extract_page_number({"metadata": {"page": 0}}, 0) == 1
        assert extract_page_number({"metadata": {"page": 1}}, 1) == 2
        assert extract_page_number({}, 0) == 1
        assert extract_page_number({}, 2) == 3


def create_sample_pdf(pdf_path: Path, num_pages: int = 2) -> Path:
    """Helper to create a simple multi-page PDF using PyMuPDF."""
    doc = pymupdf.open()
    for i in range(num_pages):
        page = doc.new_page()
        page.insert_text((50, 50), f"Financial Highlights Page {i + 1}")
    doc.save(str(pdf_path))
    doc.close()
    return pdf_path


class TestPDFToMarkdownConversion:
    def test_pdf_to_markdown_single_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pdf_path = tmp_path / "apple_2024.pdf"
            create_sample_pdf(pdf_path, num_pages=2)

            out_dir = tmp_path / "markdown"
            out_file = pdf_to_markdown(pdf_path, output_dir=out_dir)

            assert out_file.exists()
            assert out_file.name == "APPLE_2024.md"

            content = out_file.read_text(encoding="utf-8")
            assert "<!-- PAGE: 1 -->" in content
            assert "<!-- PAGE: 2 -->" in content
            assert "Financial Highlights Page 1" in content

    def test_idempotency_and_force(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            pdf_path = tmp_path / "TESLA_2024.pdf"
            create_sample_pdf(pdf_path, num_pages=1)

            out_dir = tmp_path / "markdown"
            out_file = pdf_to_markdown(pdf_path, output_dir=out_dir)
            assert out_file.exists()

            # Modify out_file content to test idempotency
            out_file.write_text("CUSTOM_CONTENT", encoding="utf-8")

            # Without force, custom content remains
            pdf_to_markdown(pdf_path, output_dir=out_dir, force=False)
            assert out_file.read_text(encoding="utf-8") == "CUSTOM_CONTENT"

            # With force, content is re-generated
            pdf_to_markdown(pdf_path, output_dir=out_dir, force=True)
            assert "<!-- PAGE: 1 -->" in out_file.read_text(encoding="utf-8")

    def test_convert_directory_batch(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_dir = tmp_path / "raw_pdfs"
            out_dir = tmp_path / "markdown"
            raw_dir.mkdir()

            create_sample_pdf(raw_dir / "AAPL_2024.pdf")
            create_sample_pdf(raw_dir / "MSFT_2024.pdf")
            # Create a malformed file
            (raw_dir / "bad_filename.pdf").write_text("not a real pdf")

            res = convert_directory(input_dir=raw_dir, output_dir=out_dir)

            assert len(res["converted"]) == 2
            assert len(res["failed"]) == 1
            assert (out_dir / "AAPL_2024.md").exists()
            assert (out_dir / "MSFT_2024.md").exists()
