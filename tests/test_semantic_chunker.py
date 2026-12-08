"""Unit tests for backend.chunking.semantic_chunker (Phase 4).

These tests are deterministic and do not require a live Ollama instance: they
inject a fake content-based embedder so semantic grouping behaviour is
verifiable in isolation.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

import numpy as np
import pytest

from backend.chunking.semantic_chunker import (
    Chunk,
    SemanticChunker,
    chunk_directory,
    parse_entity_metadata,
)


class FakeEmbedder:
    """Deterministic content-based embedder for tests.

    Similar sentences (sharing words) produce similar vectors, so the
    cosine-threshold splitter groups them; dissimilar ones split.
    """

    DIM = 16

    @classmethod
    def _slot(cls, word: str) -> int:
        return int(hashlib.sha256(word.encode()).hexdigest(), 16) % cls.DIM

    def _vector(self, text: str) -> list[float]:
        vec = np.zeros(self.DIM, dtype="float64")
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[self._slot(word)] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = vec / norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


@pytest.fixture
def chunker() -> SemanticChunker:
    return SemanticChunker(embedder=FakeEmbedder(), cosine_threshold=0.7, max_sentences=3)


SAMPLE_MARKDOWN = """# Revenues
<!-- PAGE: 1 -->
Revenue grew to a record level. Gross margin improved further. Operating income rose.
| Metric | Value |
| --- | --- |
| Revenue | 300 |
<!-- PAGE: 2 -->
## Debt
Debt levels climbed. Interest expense increased sharply.
"""


class TestEntityParsing:
    def test_known_company_and_ticker(self):
        for name, company, ticker in [
            ("APPLE_2024.md", "Apple", "AAPL"),
            ("aapl_2024.md", "Apple", "AAPL"),
            ("TESLA_2024.md", "Tesla", "TSLA"),
            ("tsla_2024.md", "Tesla", "TSLA"),
            ("MICROSOFT_2024.md", "Microsoft", "MSFT"),
            ("msft_2024.md", "Microsoft", "MSFT"),
        ]:
            meta = parse_entity_metadata(name)
            assert meta is not None
            assert meta["company"] == company
            assert meta["ticker"] == ticker
            assert meta["fiscal_year"] == 2024

    def test_10k_suffix(self):
        meta = parse_entity_metadata("AAPL_2024_10K.md")
        assert meta is not None
        assert meta["ticker"] == "AAPL"
        assert meta["fiscal_year"] == 2024

    def test_fallback_unknown_prefix(self):
        meta = parse_entity_metadata("GOOGLE_2023.md")
        assert meta is not None
        assert meta["ticker"] == "GOOGLE"
        assert meta["company"] == "Google"
        assert meta["matched"] is False

    def test_invalid_filename(self):
        assert parse_entity_metadata("README.md") is None
        assert parse_entity_metadata("no_year.md") is None
        assert parse_entity_metadata("AAPL_24.md") is None


class TestChunkMetadata:
    def test_table_kept_intact_and_tagged(self, chunker):
        entity = {"company": "Apple", "ticker": "AAPL", "fiscal_year": 2024}
        chunks = chunker.chunk_markdown(
            SAMPLE_MARKDOWN,
            company=entity["company"],
            ticker=entity["ticker"],
            fiscal_year=entity["fiscal_year"],
        )
        table_chunks = [c for c in chunks if "|" in c.text]
        assert table_chunks, "expected a table chunk"
        table = table_chunks[0]
        assert "| --- |" in table.text
        assert "| Revenue | 300 |" in table.text
        assert table.page_number == 1
        assert table.section == "Revenues"

    def test_page_and_section_tracking(self, chunker):
        chunks = chunker.chunk_markdown(
            SAMPLE_MARKDOWN, company="Apple", ticker="AAPL", fiscal_year=2024
        )
        # Debt prose lives on page 2 under section "Debt".
        debt = [c for c in chunks if "Debt" == c.section]
        assert debt and all(c.page_number == 2 for c in debt)
        # Revenues prose lives on page 1 under section "Revenues".
        rev = [c for c in chunks if c.section == "Revenues" and "|" not in c.text]
        assert rev and all(c.page_number == 1 for c in rev)

    def test_required_record_keys(self, chunker):
        chunk = chunker.chunk_markdown(
            SAMPLE_MARKDOWN, company="Apple", ticker="AAPL", fiscal_year=2024
        )[0]
        record = chunk.as_record()
        for key in ("chunk_id", "company", "ticker", "fiscal_year", "section", "page_number", "text"):
            assert key in record, f"missing record key: {key}"
        assert isinstance(record["fiscal_year"], int)
        assert isinstance(record["page_number"], int)
        assert isinstance(record["chunk_id"], str) and len(record["chunk_id"]) == 64


class TestDeterminism:
    def test_chunk_ids_are_deterministic(self, chunker):
        kwargs = dict(company="Apple", ticker="AAPL", fiscal_year=2024)
        first = [c.as_record() for c in chunker.chunk_markdown(SAMPLE_MARKDOWN, **kwargs)]
        second = [c.as_record() for c in chunker.chunk_markdown(SAMPLE_MARKDOWN, **kwargs)]
        assert [r["chunk_id"] for r in first] == [r["chunk_id"] for r in second]
        assert len({r["chunk_id"] for r in first}) == len(first)


class TestEmbeddingFallback:
    def test_no_embedder_still_produces_chunks(self):
        fallback = SemanticChunker(embedder=None, max_sentences=2)
        chunks = fallback.chunk_markdown(
            SAMPLE_MARKDOWN, company="Apple", ticker="AAPL", fiscal_year=2024
        )
        assert len(chunks) > 0
        assert all(isinstance(c.page_number, int) for c in chunks)


def test_chunk_directory_smoke(tmp_path):
    # Write a tiny eligible file and run chunk_directory with a fake chunker.
    src = tmp_path / "MSFT_2024.md"
    src.write_text("# Overview\n<!-- PAGE: 1 -->\nRevenue was steady.\n", encoding="utf-8")

    class RecordingChunker(SemanticChunker):
        def __init__(self):
            super().__init__(embedder=FakeEmbedder())
        def embedding_dimension(self):
            return 16

    summary = chunk_directory(tmp_path, chunker=RecordingChunker(), limit=1)
    assert summary.files == 1
    assert summary.chunks >= 1
    assert summary.embedding_dimension == 16
    assert summary.per_file[0]["ticker"] == "MSFT"
