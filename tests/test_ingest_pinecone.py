"""Tests for backend.ingestion.ingest_pinecone (Phase 6 orchestrator).

Uses a tmp Markdown fixture, a fake (windowed) chunker, fake embedder, and a
fake store — no network, no Pinecone, no Ollama.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from backend.chunking.semantic_chunker import Chunk, SemanticChunker
from backend.ingestion.ingest_pinecone import (
    IngestSummary,
    discover_markdown_files,
    ingest_markdown_files,
)


SAMPLE_MARKDOWN = """# Overview
<!-- PAGE: 1 -->
Revenue was steady. Margin improved further.
| Metric | Value |
| --- | --- |
| Revenue | 300 |
<!-- PAGE: 2 -->
## Debt
Debt levels climbed. Interest expense increased.
"""


class FakeEmbedder:
    def __init__(self) -> None:
        self.calls: list[int] = []

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(len(texts))
        return [[0.01] * 768 for _ in texts]


class FakeStore:
    def __init__(self) -> None:
        self.upserts: list[dict[str, Any]] = []

    def upsert(self, vectors: list[list[float]], chunks: list[Chunk],
               namespace: str | None = None, source_file: str | None = None) -> int:
        self.upserts.append(
            {
                "ids": [c.chunk_id for c in chunks],
                "source_file": source_file,
                "namespace": namespace,
            }
        )
        return len(chunks)


class _NoEmbedder:
    """Forces the chunker's deterministic windowed fallback (no Ollama needed)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embeddings disabled in unit tests")

    embed_query = embed_documents


class RecordingChunker(SemanticChunker):
    """Windowed chunker (no Ollama) that records chunked files."""

    def __init__(self) -> None:
        super().__init__(embedder=_NoEmbedder(), max_sentences=2)

    def embedding_dimension(self) -> int | None:
        return None


@pytest.fixture
def md_dir(tmp_path) -> Any:
    (tmp_path / "MSFT_2025.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
    (tmp_path / "AAPL_2024_10K.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
    (tmp_path / "README.md").write_text("not a filing\n", encoding="utf-8")
    return tmp_path


class TestDiscovery:
    def test_only_eligible_files(self, md_dir):
        files = discover_markdown_files(md_dir)
        names = [p.name for p in files]
        assert names == ["AAPL_2024_10K.md", "MSFT_2025.md"]  # sorted, README excluded

    def test_limit(self, md_dir):
        files = discover_markdown_files(md_dir, limit=1)
        assert [p.name for p in files] == ["AAPL_2024_10K.md"]

    def test_empty_dir(self, tmp_path):
        assert discover_markdown_files(tmp_path) == []


class TestIngest:
    def test_ingest_all_files_with_metadata(self, md_dir):
        store, embedder = FakeStore(), FakeEmbedder()
        summary = ingest_markdown_files(
            md_dir, store=store, embedder=embedder, chunker=RecordingChunker()
        )
        assert isinstance(summary, IngestSummary)
        assert summary.files == 2
        assert summary.chunks >= 2
        assert summary.upserted == summary.chunks
        assert summary.failed == []
        assert len(store.upserts) == 2
        assert store.upserts[0]["source_file"] == "AAPL_2024_10K.md"
        assert embedder.calls[0] > 0

    def test_dry_run_skips_store(self, md_dir):
        store, embedder = FakeStore(), FakeEmbedder()
        summary = ingest_markdown_files(
            md_dir, store=store, embedder=embedder, chunker=RecordingChunker(), dry_run=True
        )
        assert summary.dry_run is True
        assert summary.files == 2
        assert summary.upserted == 0
        assert store.upserts == []  # nothing sent to Pinecone

    def test_dry_run_needs_no_store(self, md_dir):
        embedder = FakeEmbedder()
        summary = ingest_markdown_files(
            md_dir, embedder=embedder, chunker=RecordingChunker(), dry_run=True
        )
        assert summary.files == 2 and summary.failed == []

    def test_idempotent_rerun_same_ids(self, md_dir):
        store = FakeStore()
        chunker = RecordingChunker()
        run1 = ingest_markdown_files(md_dir, store=store, embedder=FakeEmbedder(), chunker=chunker)
        ids_run1 = [i for u in store.upserts for i in u["ids"]]
        store2 = FakeStore()
        run2 = ingest_markdown_files(
            md_dir, store=store2, embedder=FakeEmbedder(), chunker=RecordingChunker()
        )
        ids_run2 = [i for u in store2.upserts for i in u["ids"]]
        assert run1.chunks == run2.chunks
        assert ids_run1 == ids_run2  # deterministic chunk_ids -> idempotent upserts

    def test_failed_file_is_isolated(self, md_dir, monkeypatch):
        store, embedder = FakeStore(), FakeEmbedder()

        class ExplodingChunker(RecordingChunker):
            def chunk_file(self, path):
                if path.name == "MSFT_2025.md":
                    raise RuntimeError("simulated Ollama outage")
                return super().chunk_file(path)

        summary = ingest_markdown_files(
            md_dir, store=store, embedder=embedder, chunker=ExplodingChunker()
        )
        assert summary.files == 1  # only the healthy file completed
        assert len(summary.failed) == 1
        assert summary.failed[0]["file"].endswith("MSFT_2025.md")
        assert "simulated Ollama outage" in summary.failed[0]["error"]

    def test_empty_markdown_produces_no_chunks(self, tmp_path):
        (tmp_path / "GOOG_2023.md").write_text("\n\n", encoding="utf-8")
        store = FakeStore()
        summary = ingest_markdown_files(
            tmp_path, store=store, embedder=FakeEmbedder(), chunker=RecordingChunker()
        )
        assert summary.files == 1
        assert summary.chunks == 0
        assert store.upserts == []
        assert summary.failed == []

    def test_summary_to_dict(self, md_dir):
        summary = ingest_markdown_files(
            md_dir, store=FakeStore(), embedder=FakeEmbedder(), chunker=RecordingChunker()
        )
        data = summary.to_dict()
        assert data["files"] == 2
        assert data["dry_run"] is False
        assert data["failed"] == []


class TestCLI:
    def test_main_dry_run_prints_json(self, md_dir, monkeypatch, capsys):
        import backend.ingestion.ingest_pinecone as mod

        monkeypatch.setattr(sys, "argv", ["ingest_pinecone", "--input-dir", str(md_dir), "--dry-run"])
        # Inject fakes so no Ollama/Pinecone are touched.
        monkeypatch.setattr(mod, "OllamaEmbedder", lambda: FakeEmbedder())
        monkeypatch.setattr(mod, "PineconeStore", lambda **_: FakeStore())

        mod.main()
        out = capsys.readouterr().out
        assert '"dry_run": true' in out
        assert '"files": 2' in out
