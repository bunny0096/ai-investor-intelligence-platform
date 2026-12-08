"""Tests for backend.extraction.kpi_extractor + run_kpi_extraction (Phase 7).

Fakes: ``FakeLLM`` (scripted ``generate_structured``), ``FakeStore`` (records
``similarity_search`` calls), and a windowed chunker (no Ollama). Live smoke
tests are skipif-gated on Ollama reachability, mirroring test_ollama_llm.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

import chunking.semantic_chunker as csm
import extraction.kpi_extractor as kx
import extraction.run_kpi_extraction as rke
from extraction.kpi_extractor import (
    Citation,
    CitationModel,
    DEFAULT_EXTRACT_MAX_TOKENS,
    KPI,
    KPIExtractor,
    KPIPayload,
    KPIRecord,
    AuxiliaryMetrics,
    clamp_confidence,
    derive_fcf,
    derive_operating_margin,
    parse_displayed_value,
    select_chunks,
    to_canonical,
)
from extraction.run_kpi_extraction import discover_targets, run_extraction
from vectorstore.pinecone_store import PineconeConfigError, RetrievedChunk


SAMPLE_MARKDOWN = """# CONSOLIDATED FINANCIAL STATEMENTS
<!-- PAGE: 70 -->
## **SUMMARY OF OPERATIONS**
Segment results followed the prior year pattern.
Investment in research continued.
|**(In millions)**|**2024**|**2023**|
| --- | --- | --- |
|**Total revenue**|**267,864**|**247,644**|
|**Income from operations**|**84,864**|**77,644**|
|**Net income**|**88,136**|**72,748**|
<!-- PAGE: 78 -->
## **BALANCE SHEETS**
Liquidity remained strong at year end.
Maturity profile is staggered.
|**(In millions)**|||
| --- | --- | --- |
|**Short-term debt**|**9,467**|**7,608**|
|**Long-term debt**|**20,465**|**41,201**|
<!-- PAGE: 82 -->
## **CASH FLOWS STATEMENTS**
Cash generation stayed robust.
Capital spending increased.
|**(In millions)**|||
| --- | --- | --- |
|**Net cash provided by operating activities**|**94,930**|**79,505**|
|**Purchases of property and equipment**|**17,101**|**14,647**|
"""

LIVE_EXCERPT = """## SUMMARY OF OPERATIONS
The table below summarizes fiscal year 2024 results.
|**(In millions)**|**2024**|**2023**|
| --- | --- | --- |
|**Total revenue**|**267,864**|**247,644**|
|**Income from operations**|**84,864**|**77,644**|
|**Net income**|**88,136**|**72,748**|
## BALANCE SHEETS
Debt outstanding at year end.
|**(In millions)**|||
| --- | --- | --- |
|**Short-term debt**|**9,467**|**7,608**|
|**Long-term debt**|**20,465**|**41,201**|
## CASH FLOWS STATEMENTS
|**(In millions)**|||
| --- | --- | --- |
|**Net cash provided by operating activities**|**94,930**|**79,505**|
|**Purchases of property and equipment**|**17,101**|**14,647**|
"""


class _NoEmbedder:
    """Forces the chunker's deterministic windowed fallback (no Ollama needed)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embeddings disabled in unit tests")

    embed_query = embed_documents


class RecordingChunker(csm.SemanticChunker):
    """Windowed chunker (no Ollama) that records chunked files."""

    def __init__(self, max_sentences: int = 2) -> None:
        super().__init__(embedder=_NoEmbedder(), max_sentences=max_sentences)
        self.chunked: list[str] = []

    def embedding_dimension(self) -> int | None:
        return None

    def chunk_file(self, path: Any) -> Any:
        out = super().chunk_file(path)
        self.chunked.append(Path(path).name)
        return out


class FakeLLM:
    """Scripted LLM: returns a canned KPIPayload and records call kwargs."""

    def __init__(self, payload: KPIPayload | None = None, raises: Exception | None = None) -> None:
        self.payload = payload if payload is not None else KPIPayload()
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    def generate_structured(
        self,
        prompt: str,
        *,
        schema: Any = None,
        system: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> KPIPayload:
        self.calls.append({"prompt": prompt, "system": system, "max_tokens": max_tokens})
        if self.raises:
            raise self.raises
        return self.payload


class FakeStore:
    """Records similarity_search calls; returns canned RetrievedChunks."""

    def __init__(self, chunks: list[RetrievedChunk] | None = None, error: Exception | None = None) -> None:
        self.chunks = chunks or []
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def similarity_search(
        self,
        text: str,
        top_k: int = 5,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        namespace: str | None = None,
        embedder: Any = None,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {"text": text, "top_k": top_k, "ticker": ticker, "fiscal_year": fiscal_year}
        )
        if self.error is not None:
            raise self.error
        return list(self.chunks)


def _index_of(chunks: list[Any], needle: str) -> int:
    for i, chunk in enumerate(chunks):
        if needle in chunk.text:
            return i
    raise AssertionError(f"no chunk containing {needle!r}")


def _canned_payload(idx: dict[str, int]) -> KPIPayload:
    """All six KPIs: FCF + margin reported null (derived), rest with citations."""

    def cit(key: str, page: int) -> list[CitationModel]:
        return [CitationModel(chunk_index=idx[key], page_number=page)]

    return KPIPayload(
        kpis=[
            KPIRecord(
                metric_name="Revenue",
                value=267864,
                value_display="267,864",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
                citations=cit("ops", 70),
            ),
            KPIRecord(
                metric_name="Net Income",
                value=88136,
                value_display="88,136",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
                citations=cit("ops", 70),
            ),
            KPIRecord(
                metric_name="Operating Cash Flow",
                value=94930,
                value_display="94,930",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.95,
                citations=cit("cash", 82),
            ),
            KPIRecord(metric_name="Free Cash Flow", value=None, unit="USD", period="FY2024"),
            KPIRecord(
                metric_name="Total Debt",
                value=29932,
                value_display="29,932",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.8,
                citations=cit("balance", 78),
            ),
            KPIRecord(metric_name="Operating Margin", value=None, unit="percent", period="FY2024"),
        ],
        auxiliary=AuxiliaryMetrics(
            capital_expenditures=KPIRecord(
                metric_name="Capital Expenditures",
                value=17101,
                value_display="17,101",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
                citations=cit("cash", 82),
            ),
            operating_income=KPIRecord(
                metric_name="Operating Income",
                value=84864,
                value_display="84,864",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
                citations=cit("ops", 70),
            ),
        ),
    )


def _canned_payload_plain() -> KPIPayload:
    """Same figures, no citations and no explicit null KPI records."""
    return KPIPayload(
        kpis=[
            KPIRecord(
                metric_name="Revenue",
                value=267864,
                value_display="267,864",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
            ),
            KPIRecord(
                metric_name="Net Income",
                value=88136,
                value_display="88,136",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
            ),
            KPIRecord(
                metric_name="Operating Cash Flow",
                value=94930,
                value_display="94,930",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.95,
            ),
            KPIRecord(
                metric_name="Total Debt",
                value=29932,
                value_display="29,932",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.8,
            ),
        ],
        auxiliary=AuxiliaryMetrics(
            capital_expenditures=KPIRecord(
                metric_name="Capital Expenditures",
                value=17101,
                value_display="17,101",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
            ),
            operating_income=KPIRecord(
                metric_name="Operating Income",
                value=84864,
                value_display="84,864",
                scale="millions",
                unit="USD",
                period="FY2024",
                confidence=0.9,
            ),
        ),
    )


def _retrieved(section: str, page: int, chunk_index: int, text: str, score: float) -> RetrievedChunk:
    metadata = {
        "section": section,
        "page_number": page,
        "chunk_index": chunk_index,
        "ticker": "MSFT",
        "fiscal_year": 2024,
        "document": "MSFT_2024.md",
        "text": text,
    }
    return RetrievedChunk(text=text, score=score, metadata=metadata)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------
class TestParseDisplayedValue:
    def test_suffixed_values(self):
        assert parse_displayed_value("$94.9B") == (94.9, "billions")
        assert parse_displayed_value("$2.7B") == (2.7, "billions")
        assert parse_displayed_value("94,930M") == (94930.0, "millions")
        assert parse_displayed_value("1,234K") == (1234.0, "thousands")

    def test_percent_and_plain(self):
        assert parse_displayed_value("37.5%") == (37.5, "percent")
        assert parse_displayed_value("94,930") == (94930.0, None)
        assert parse_displayed_value("USD 1.2B") == (1.2, "billions")

    def test_parenthesized_negative(self):
        assert parse_displayed_value("(1,234)") == (-1234.0, None)

    def test_missing_or_garbage(self):
        assert parse_displayed_value(None) == (None, None)
        assert parse_displayed_value("") == (None, None)
        assert parse_displayed_value("n/a") == (None, None)


class TestToCanonical:
    def test_scale_factors(self):
        assert to_canonical(94930, "millions") == 94_930_000_000
        assert to_canonical(2.7, "billions") == 2_700_000_000
        assert to_canonical(500, "thousands") == 500_000
        assert to_canonical(500, None) == 500
        assert to_canonical(500, "unspecified") == 500

    def test_percent_passthrough(self):
        assert to_canonical(37.5, "percent", "percent") == 37.5
        assert to_canonical(37.5, "millions", "percent") == 37.5  # never scaled

    def test_double_scaling_guard(self):
        # Already-expanded numbers are not multiplied a second time.
        assert to_canonical(94_930_000_000, "millions") == 94_930_000_000
        assert to_canonical(94_930_000_000, "billions") == 94_930_000_000
        assert to_canonical(None, "millions") is None

    def test_negative_values(self):
        assert to_canonical(-1234, "millions") == -1_234_000_000


class TestClampConfidence:
    def test_clamps_and_defaults(self):
        assert clamp_confidence(1.5) == 1.0
        assert clamp_confidence(-0.2) == 0.0
        assert clamp_confidence(0.4) == 0.4
        assert clamp_confidence(None) == 0.0
        assert clamp_confidence("high") == 0.0


# ---------------------------------------------------------------------------
# Chunk pre-filtering
# ---------------------------------------------------------------------------
class TestSelectChunks:
    def _filler(self, count: int, text: str = "Unrelated prose sentence.", section: str = "FILLER") -> list[Any]:
        return [
            type("C", (), {
                "chunk_id": f"c{i}",
                "section": section,
                "page_number": 1,
                "text": text,
                "chunk_index": i,
            })()
            for i in range(count)
        ]

    def test_prefers_statement_chunks(self):
        filler = self._filler(30)
        statements = [
            type("C", (), {
                "chunk_id": "ops",
                "section": "SUMMARY OF OPERATIONS",
                "page_number": 70,
                "text": "| (In millions) |\n| Total revenue | 267,864 |",
                "chunk_index": 30,
            })(),
            type("C", (), {
                "chunk_id": "bs",
                "section": "BALANCE SHEETS",
                "page_number": 78,
                "text": "| Total debt | 29,932 | (in millions)",
                "chunk_index": 31,
            })(),
            type("C", (), {
                "chunk_id": "cf",
                "section": "CASH FLOWS",
                "page_number": 82,
                "text": "| Operating cash flow | 94,930 | (in millions)",
                "chunk_index": 32,
            })(),
        ]
        selected = select_chunks(filler + statements, top=5)
        assert len(selected) == 5
        ids = {c.chunk_id for c in selected}
        assert {"ops", "bs", "cf"}.issubset(ids)

    def test_deterministic(self):
        chunks = self._filler(30)
        first = select_chunks(chunks, top=15)
        second = select_chunks(chunks, top=15)
        assert [c.chunk_id for c in first] == [c.chunk_id for c in second]

    def test_fallback_to_filing_order_when_nothing_scores(self):
        chunks = self._filler(30, text="Plain accounting policy prose.", section="NOTES")
        selected = select_chunks(chunks, top=5)
        assert [c.chunk_index for c in selected] == [0, 1, 2, 3, 4]

    def test_returns_all_when_below_top(self):
        chunks = self._filler(10)
        assert select_chunks(chunks, top=15) == chunks


# ---------------------------------------------------------------------------
# Derived metrics
# ---------------------------------------------------------------------------
class TestDerived:
    def _kpi(self, name: str, value: float | None, conf: float = 0.9) -> KPI:
        return KPI(metric_name=name, value=value, confidence=conf, currency="USD")

    def test_fcf(self):
        kpi = derive_fcf(
            self._kpi("Operating Cash Flow", 94_930_000_000),
            self._kpi("Capital Expenditures", 17_101_000_000, 0.85),
        )
        assert kpi is not None
        assert kpi.value == 77_829_000_000
        assert kpi.derived is True
        assert kpi.confidence == 0.85  # min of component confidences

    def test_fcf_none_when_component_missing(self):
        assert derive_fcf(None, None) is None
        assert derive_fcf(self._kpi("OCF", None), self._kpi("CapEx", 1.0)) is None

    def test_operating_margin(self):
        kpi = derive_operating_margin(
            self._kpi("Operating Income", 84_864_000_000, 0.8),
            self._kpi("Revenue", 267_864_000_000),
        )
        assert kpi is not None
        assert abs(kpi.value - 84864 / 267864 * 100) < 1e-6
        assert kpi.unit == "percent"
        assert kpi.derived is True

    def test_margin_none_on_zero_revenue(self):
        assert derive_operating_margin(self._kpi("OI", 5.0), self._kpi("Rev", 0.0)) is None


# ---------------------------------------------------------------------------
# Direct extraction mode
# ---------------------------------------------------------------------------
class TestExtractDirect:
    @pytest.fixture
    def sample_chunks(self, tmp_path) -> list[Any]:
        (tmp_path / "MSFT_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        chunker = RecordingChunker()
        _entity, chunks = chunker.chunk_file(tmp_path / "MSFT_2024.md")
        return chunks

    def _idx(self, chunks: list[Any]) -> dict[str, int]:
        return {
            "ops": _index_of(chunks, "Total revenue"),
            "balance": _index_of(chunks, "Short-term debt"),
            "cash": _index_of(chunks, "Net cash provided by operating activities"),
        }

    def _views(self, chunks: list[Any]) -> list[Any]:
        return [
            kx._ChunkView(c.chunk_id, c.section, c.page_number, c.text, "MSFT_2024.md")
            for c in chunks
        ]

    def test_all_six_with_citations_and_derived(self, sample_chunks):
        views = self._views(sample_chunks)
        fake = FakeLLM(_canned_payload(self._idx(sample_chunks)))
        kpis = KPIExtractor(llm=fake).extract(
            kx._build_context(views), ticker="MSFT", fiscal_year=2024, chunks=views
        )
        by_name = {k.metric_name: k for k in kpis}
        assert list(by_name) == list(kx._METRIC_ORDER)  # full record, canonical order

        revenue = by_name["Revenue"]
        assert revenue.value == 267_864_000_000  # 267,864 millions -> raw USD
        assert revenue.value_display == "267,864"
        assert revenue.scale == "millions"
        assert revenue.ticker == "MSFT"
        assert revenue.fiscal_year == 2024
        assert revenue.source_page == 70
        assert revenue.citations[0].chunk_id == sample_chunks[self._idx(sample_chunks)["ops"]].chunk_id
        assert revenue.citations[0].source_file == "MSFT_2024.md"

        fcf = by_name["Free Cash Flow"]
        assert fcf.value == 77_829_000_000  # 94,930 - 17,101 (millions)
        assert fcf.derived is True

        margin = by_name["Operating Margin"]
        assert margin.derived is True
        assert abs(margin.value - 84864 / 267864 * 100) < 1e-6
        assert margin.unit == "percent"

    def test_found_only_without_fiscal_year(self, sample_chunks):
        views = self._views(sample_chunks)
        payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Revenue",
                    value=267864,
                    value_display="267,864",
                    scale="millions",
                    confidence=0.9,
                ),
                KPIRecord(metric_name="Net Income", value=None),
            ]
        )
        fake = FakeLLM(payload)
        kpis = KPIExtractor(llm=fake).extract(kx._build_context(views), ticker="MSFT")
        assert [k.metric_name for k in kpis] == ["Revenue"]
        assert all(k.value is not None for k in kpis)

    def test_missing_metric_is_none_with_zero_confidence(self, sample_chunks):
        views = self._views(sample_chunks)
        payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Revenue",
                    value=267864,
                    value_display="267,864",
                    scale="millions",
                    confidence=0.9,
                ),
                KPIRecord(metric_name="Net Income", value=None),
                KPIRecord(metric_name="Operating Cash Flow", value=None),
                KPIRecord(metric_name="Free Cash Flow", value=None),
                KPIRecord(metric_name="Total Debt", value=None),
                KPIRecord(metric_name="Operating Margin", value=None),
            ]
        )
        fake = FakeLLM(payload)
        kpis = KPIExtractor(llm=fake).extract(
            kx._build_context(views), ticker="MSFT", fiscal_year=2024, chunks=views
        )
        by_name = {k.metric_name: k for k in kpis}
        assert len(kpis) == 6  # full record even with mostly-missing data
        assert by_name["Net Income"].value is None
        assert by_name["Net Income"].confidence == 0.0
        # No auxiliary figures -> nothing can be derived, no invented numbers.
        assert by_name["Free Cash Flow"].value is None
        assert by_name["Operating Margin"].value is None

    def test_confidence_clamped(self):
        payload = KPIPayload(
            kpis=[
                KPIRecord(metric_name="Revenue", value=100, confidence=1.5, scale="millions"),
                KPIRecord(metric_name="Net Income", value=50, confidence=-0.2, scale="millions"),
            ]
        )
        fake = FakeLLM(payload)
        kpis = KPIExtractor(llm=fake).extract("text", ticker="MSFT", fiscal_year=2024)
        by_name = {k.metric_name: k for k in kpis}
        assert by_name["Revenue"].confidence == 1.0
        assert by_name["Net Income"].confidence == 0.0

    def test_double_scaling_guarded_via_display_and_value(self):
        # value_display stem: "$94,930M" -> 94,930 -> x1e6 (raw 94_930_000_000 path
        # would be double-scaled; the guard keeps both routes equal).
        display_payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Revenue",
                    value=94_930_000_000,  # already expanded by the model
                    value_display="$94,930M",
                )
            ]
        )
        kpis = KPIExtractor(llm=FakeLLM(display_payload)).extract(
            "text", ticker="MSFT", fiscal_year=2024
        )
        assert kpis[0].value == 94_930_000_000

        raw_payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Revenue",
                    value=94_930_000_000,
                    scale="millions",  # model claimed a scale on an expanded number
                )
            ]
        )
        kpis = KPIExtractor(llm=FakeLLM(raw_payload)).extract(
            "text", ticker="MSFT", fiscal_year=2024
        )
        assert kpis[0].value == 94_930_000_000  # guard: not multiplied again

    def test_reported_fcf_kept_not_derived(self, sample_chunks):
        payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Free Cash Flow",
                    value=77829,
                    value_display="77,829",
                    scale="millions",
                    unit="USD",
                    period="FY2024",
                    confidence=0.7,
                ),
            ]
        )
        fake = FakeLLM(payload)
        views = self._views(sample_chunks)
        kpis = KPIExtractor(llm=fake).extract(
            kx._build_context(views), ticker="MSFT", fiscal_year=2024, chunks=views
        )
        fcf = {k.metric_name: k for k in kpis}["Free Cash Flow"]
        assert fcf.derived is False
        assert fcf.value == 77_829_000_000

    def test_max_tokens_default_and_override(self, sample_chunks):
        fake = FakeLLM()
        KPIExtractor(llm=fake).extract("text", ticker="MSFT", fiscal_year=2024)
        assert fake.calls[0]["max_tokens"] == DEFAULT_EXTRACT_MAX_TOKENS == 2048

        fake2 = FakeLLM()
        KPIExtractor(llm=fake2, max_tokens=4096).extract("text", ticker="MSFT")
        assert fake2.calls[0]["max_tokens"] == 4096

    def test_prompt_lists_all_six_and_forbids_invention(self):
        fake = FakeLLM()
        KPIExtractor(llm=fake).extract("text", ticker="MSFT", fiscal_year=2024)
        prompt = fake.calls[0]["prompt"]
        for name in ("Revenue", "Net Income", "Operating Cash Flow", "Free Cash Flow", "Total Debt", "Operating Margin"):
            assert name in prompt
        assert "never invent" in prompt

    def test_out_of_range_chunk_index_ignored(self):
        views = [kx._ChunkView("abc", "SECTION", 7, "text", "MSFT_2024.md")]
        payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Revenue",
                    value=100,
                    citations=[CitationModel(chunk_index=99, section="LOST", page_number=1)],
                )
            ]
        )
        kpis = KPIExtractor(llm=FakeLLM(payload)).extract("text", chunks=views)
        citation = kpis[0].citations[0]
        assert citation.chunk_index == 99
        assert citation.chunk_id is None  # no chunk to resolve against


# ---------------------------------------------------------------------------
# extract_for_filing: markdown mode
# ---------------------------------------------------------------------------
class TestExtractForFilingMarkdown:
    def test_markdown_mode_full_record(self, tmp_path):
        (tmp_path / "MSFT_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        chunker = RecordingChunker()
        _entity, chunks = chunker.chunk_file(tmp_path / "MSFT_2024.md")
        fake = FakeLLM(_canned_payload(self._idx(chunks)))
        result = KPIExtractor(llm=fake).extract_for_filing(
            "MSFT", 2024, source="markdown", chunker=chunker, input_dir=tmp_path
        )
        assert result.error is None
        assert len(result.kpis) == 6
        assert result.period == "FY2024"
        assert result.auxiliary["capital_expenditures"]["value"] == 17_101_000_000
        assert result.auxiliary["operating_income"]["value"] == 84_864_000_000
        assert "Free Cash Flow" in result.methodology
        assert "Operating Margin" in result.methodology
        assert all(k.confidence == 0.0 or 0.0 <= k.confidence <= 1.0 for k in result.kpis)

    @staticmethod
    def _idx(chunks: list[Any]) -> dict[str, int]:
        return {
            "ops": _index_of(chunks, "Total revenue"),
            "balance": _index_of(chunks, "Short-term debt"),
            "cash": _index_of(chunks, "Net cash provided by operating activities"),
        }

    def test_chunker_default_is_lazy_windowed(self, tmp_path, monkeypatch):
        (tmp_path / "MSFT_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        constructed: dict[str, bool] = {}

        class WindowedOnly(csm.SemanticChunker):
            def __init__(self, **kwargs: Any) -> None:
                assert kwargs.get("embedder") is None  # no Ollama embedder built
                super().__init__(embedder=None, max_sentences=2)
                constructed["called"] = True

        monkeypatch.setattr(csm, "SemanticChunker", WindowedOnly)
        result = KPIExtractor(llm=FakeLLM(_canned_payload_plain())).extract_for_filing(
            "MSFT", 2024, source="markdown", input_dir=tmp_path
        )
        assert result.error is None
        assert constructed.get("called")

    def test_missing_markdown_records_error(self, tmp_path):
        result = KPIExtractor(llm=FakeLLM()).extract_for_filing(
            "MSFT", 2024, source="markdown", input_dir=tmp_path
        )
        assert result.error is not None
        assert "no Markdown filing" in result.error
        assert result.kpis == []

    def test_pre_filter_limits_context(self, tmp_path):
        long_md = (
            "# FILING\n<!-- PAGE: 1 -->\n"
            + "\n".join(f"Unrelated note number {i} about governance policies." for i in range(40))
            + "\n"
        )
        (tmp_path / "MSFT_2024.md").write_text(long_md, encoding="utf-8")
        fake = FakeLLM(_canned_payload_plain())
        result = KPIExtractor(llm=fake).extract_for_filing(
            "MSFT",
            2024,
            source="markdown",
            chunker=RecordingChunker(),
            top_chunks=12,
            input_dir=tmp_path,
        )
        assert result.error is None
        prompt = fake.calls[0]["prompt"]
        for i in range(12):
            assert f"[{i}] " in prompt
        assert "[12] " not in prompt


# ---------------------------------------------------------------------------
# extract_for_filing: pinecone mode
# ---------------------------------------------------------------------------
class TestExtractForFilingPinecone:
    def test_three_targeted_queries_with_filters(self):
        chunks = [
            _retrieved("SUMMARY OF OPERATIONS", 70, 3, "Total revenue 267,864", 0.91),
            _retrieved("BALANCE SHEETS", 78, 6, "Total debt 29,932", 0.84),
        ]
        fake = FakeLLM(_canned_payload_plain())
        store = FakeStore(chunks)
        KPIExtractor(llm=fake).extract_for_filing(
            "MSFT", 2024, source="pinecone", store=store
        )
        assert len(store.calls) == 3
        for call in store.calls:
            assert call["ticker"] == "MSFT"
            assert call["fiscal_year"] == 2024
            assert call["top_k"] == 6
        queries = " ".join(c["text"].lower() for c in store.calls)
        assert "revenue" in queries
        assert "debt" in queries
        assert "cash flows" in queries

    def test_dedupe_and_cap_context(self):
        dup_text = "Total revenue 267,864"
        chunks = [
            _retrieved("SUMMARY OF OPERATIONS", 70, 3, dup_text, 0.9),
            _retrieved("SUMMARY OF OPERATIONS", 70, 3, dup_text, 0.8),  # duplicate
        ] + [
            _retrieved(f"SECTION {i}", i, i, f"row {i}", 0.5 - i * 0.01) for i in range(20)
        ]
        fake = FakeLLM(_canned_payload_plain())
        store = FakeStore(chunks)
        result = KPIExtractor(llm=fake).extract_for_filing(
            "MSFT",
            2024,
            source="pinecone",
            store=store,
            top_chunks=12,
        )
        assert result.error is None
        prompt = fake.calls[0]["prompt"]
        assert prompt.count(dup_text) == 1  # duplicate removed
        for i in range(12):
            assert f"[{i}] " in prompt
        assert "[12] " not in prompt

    def test_citations_from_metadata(self):
        chunks = [_retrieved("SUMMARY OF OPERATIONS", 70, 3, "Total revenue 267,864", 0.91)]
        payload = KPIPayload(
            kpis=[
                KPIRecord(
                    metric_name="Revenue",
                    value=267864,
                    value_display="267,864",
                    scale="millions",
                    confidence=0.9,
                    citations=[CitationModel(chunk_index=0)],
                )
            ]
        )
        fake = FakeLLM(payload)
        result = KPIExtractor(llm=fake).extract_for_filing(
            "MSFT", 2024, source="pinecone", store=FakeStore(chunks)
        )
        assert result.error is None
        citation = result.kpis[0].citations[0]
        assert citation.section == "SUMMARY OF OPERATIONS"
        assert citation.page_number == 70
        assert citation.source_file == "MSFT_2024.md"
        assert citation.chunk_id is None  # not carried in Pinecone metadata

    def test_store_failure_recorded(self):
        store = FakeStore([], error=PineconeConfigError("index has a document schema"))
        result = KPIExtractor(llm=FakeLLM()).extract_for_filing(
            "MSFT", 2024, source="pinecone", store=store
        )
        assert result.error is not None
        assert "document schema" in result.error
        assert result.kpis == []

    def test_unknown_source(self):
        result = KPIExtractor(llm=FakeLLM()).extract_for_filing("MSFT", 2024, source="oracle")
        assert result.error is not None
        assert "unknown source" in result.error


# ---------------------------------------------------------------------------
# Phase-8 data contract
# ---------------------------------------------------------------------------
class TestKPIContract:
    def test_to_dict_has_phase8_keys(self):
        kpi = KPI(
            "Revenue",
            267_864_000_000,
            unit="USD",
            period="FY2024",
            confidence=0.9,
            ticker="MSFT",
            fiscal_year=2024,
            citations=[
                Citation(
                    section="SUMMARY OF OPERATIONS",
                    page_number=70,
                    source_file="MSFT_2024.md",
                    chunk_id="abc123",
                )
            ],
        )
        data = kpi.to_dict()
        for key in (
            "metric_name",
            "value",
            "unit",
            "period",
            "source_page",
            "confidence",
            "currency",
            "derived",
            "ticker",
            "fiscal_year",
            "value_display",
            "scale",
            "citations",
        ):
            assert key in data, f"missing Phase-8 key {key}"
        assert data["source_page"] == 70
        # Accepted shape by AzureSQL.insert_kpis param mapping (no DB call).
        row = {
            "m": data["metric_name"],
            "v": data["value"],
            "u": data["unit"],
            "p": data["period"],
            "s": data["source_page"],
            "cf": data["confidence"],
        }
        assert row["m"] == "Revenue"
        assert row["s"] == 70

    def test_source_page_none_without_citations(self):
        assert KPI("Revenue", 1.0).source_page is None


# ---------------------------------------------------------------------------
# Orchestrator / CLI
# ---------------------------------------------------------------------------
class TestDiscoverTargets:
    def test_spec_targets_preferred(self, tmp_path):
        for name in ("MSFT_2024.md", "AAPL_2024.md", "TSLA_2024.md", "GOOG_2024.md"):
            (tmp_path / name).write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        assert discover_targets(tmp_path) == [("AAPL", 2024), ("MSFT", 2024), ("TSLA", 2024)]

    def test_falls_back_to_all_when_no_spec_present(self, tmp_path):
        (tmp_path / "GOOG_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        (tmp_path / "AMZN_2023.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        assert discover_targets(tmp_path) == [("AMZN", 2023), ("GOOG", 2024)]

    def test_ticker_and_year_filters(self, tmp_path):
        for name in ("MSFT_2024.md", "MSFT_2023.md", "AAPL_2024.md"):
            (tmp_path / name).write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        assert discover_targets(tmp_path, tickers=["msft"]) == [("MSFT", 2023), ("MSFT", 2024)]
        assert discover_targets(tmp_path, fiscal_year=2024) == [("AAPL", 2024), ("MSFT", 2024)]

    def test_empty_dir(self, tmp_path):
        assert discover_targets(tmp_path) == []


class TestRunExtraction:
    def _md(self, tmp_path: Path) -> None:
        (tmp_path / "MSFT_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        (tmp_path / "AAPL_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")

    def test_dry_run_writes_nothing_and_no_llm(self, tmp_path):
        self._md(tmp_path)
        out_dir = tmp_path / "out"
        summary = run_extraction(
            None,
            2024,
            dry_run=True,
            out_dir=out_dir,
            input_dir=tmp_path,
            chunker=RecordingChunker(),
        )
        assert summary.dry_run is True
        assert summary.targets == 2
        assert not out_dir.exists()  # nothing written
        assert summary.results == []  # no LLM calls
        assert summary.failed == []
        for entry in summary.per_target:
            assert entry["chunks_total"] > 0
            assert entry["chunks_selected"] >= 1

    def test_real_run_writes_one_json_per_target(self, tmp_path):
        self._md(tmp_path)
        fake = FakeLLM(_canned_payload_plain())
        summary = run_extraction(
            None,
            2024,
            out_dir=tmp_path / "out",
            input_dir=tmp_path,
            llm=fake,
            chunker=RecordingChunker(),
        )
        assert summary.succeeded == 2
        assert summary.failed == []
        assert sorted(Path(p).name for p in summary.written) == [
            "AAPL_2024_kpis.json",
            "MSFT_2024_kpis.json",
        ]
        data = json.loads((tmp_path / "out" / "MSFT_2024_kpis.json").read_text(encoding="utf-8"))
        for key in (
            "ticker",
            "fiscal_year",
            "currency",
            "period",
            "source",
            "generated_at",
            "kpis",
            "auxiliary",
            "methodology",
            "error",
        ):
            assert key in data, f"missing result key {key}"
        assert data["error"] is None
        assert data["ticker"] == "MSFT"
        assert data["period"] == "FY2024"
        assert len(data["kpis"]) == 6
        assert len(fake.calls) == 2  # one LLM call per target

    def test_failure_isolated_per_target(self, tmp_path):
        self._md(tmp_path)

        class ExplodingChunker(RecordingChunker):
            def chunk_file(self, path: Any) -> Any:
                if Path(path).name.startswith("MSFT"):
                    raise RuntimeError("simulated Ollama outage")
                return super().chunk_file(path)

        summary = run_extraction(
            None,
            2024,
            out_dir=tmp_path / "out",
            input_dir=tmp_path,
            llm=FakeLLM(_canned_payload_plain()),
            chunker=ExplodingChunker(),
        )
        assert summary.succeeded == 1
        assert [f["ticker"] for f in summary.failed] == ["MSFT"]
        assert "simulated Ollama outage" in summary.failed[0]["error"]
        assert any("AAPL_2024_kpis.json" in p for p in summary.written)


class TestCLI:
    def test_main_json_stdout(self, tmp_path, monkeypatch, capsys):
        (tmp_path / "MSFT_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")
        (tmp_path / "AAPL_2024.md").write_text(SAMPLE_MARKDOWN, encoding="utf-8")

        fake = FakeLLM(_canned_payload_plain())
        monkeypatch.setattr(kx, "OllamaLLMClient", lambda *a, **k: fake)

        class WindowedOnly(csm.SemanticChunker):
            def __init__(self, **kwargs: Any) -> None:
                super().__init__(embedder=None, max_sentences=2)

        monkeypatch.setattr(csm, "SemanticChunker", WindowedOnly)
        out_dir = tmp_path / "out"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run_kpi_extraction",
                "--fiscal-year",
                "2024",
                "--json",
                "--input-dir",
                str(tmp_path),
                "--out-dir",
                str(out_dir),
            ],
        )
        rke.main()
        payload = json.loads(capsys.readouterr().out)
        assert payload["summary"]["targets"] == 2
        assert payload["summary"]["succeeded"] == 2
        assert len(payload["results"]) == 2
        assert payload["results"][0]["kpis"] or payload["results"][1]["kpis"]
        assert not out_dir.exists()  # --json prints instead of writing


# ---------------------------------------------------------------------------
# Live smoke (skipped unless a local Ollama server is reachable)
# ---------------------------------------------------------------------------
def _ollama_reachable() -> bool:
    try:
        import llm.ollama_llm as m

        m._load_env_files()
        try:
            m.validate_ollama(timeout=3.0)
        except m.OllamaUnavailableError:
            return False
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _ollama_reachable(), reason="Local Ollama server not reachable")
class TestLive:
    def test_live_markdown_excerpt(self):
        extractor = KPIExtractor()  # constructs the real OllamaLLMClient
        kpis = extractor.extract(LIVE_EXCERPT, ticker="MSFT", fiscal_year=2024)
        assert len(kpis) == 6
        present = [k for k in kpis if k.value is not None]
        assert len(present) >= 4
        assert all(0.0 <= (k.confidence or 0.0) <= 1.0 for k in kpis)
        assert any(k.value_display for k in present)
