"""KPI extraction from filing text via local Ollama (Phase 7).

Asks the local model to pull structured financial KPIs out of a filing
context and parse the JSON tolerantly. The extractor is import-safe: the LLM
client is only constructed when extraction is called (or injected for tests).

Documented guardrail deviation for Phase 7: the ``vectorstore`` import
(pinecone mode) and the ``chunking`` import (markdown mode) are lazy — inside
the methods — so this module stays import-safe without the Pinecone SDK
installed, mirroring Phase 6's ``ingest_pinecone`` pattern. Normally only
``rag/`` and ``api/`` may call multiple layers.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from llm.ollama_llm import OllamaLLMClient

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

__all__ = [
    "Citation",
    "DEFAULT_EXTRACT_MAX_TOKENS",
    "DEFAULT_TOP_CHUNKS",
    "KPI",
    "KPIExtractionResult",
    "KPIExtractor",
    "KPIPayload",
    "KPIRecord",
    "clamp_confidence",
    "derive_fcf",
    "derive_operating_margin",
    "locate_markdown",
    "parse_displayed_value",
    "select_chunks",
    "to_canonical",
]

_SYSTEM = (
    "You extract financial KPIs from SEC filing text. "
    "Return ONLY valid JSON matching the requested schema."
)

# The 6-KPI + auxiliary + citation payload easily exceeds the client's
# 1024-token default; structured extraction always overrides it so full
# payloads never truncate mid-object.
DEFAULT_EXTRACT_MAX_TOKENS = 2048

# Full 10-K filings chunk into 250+ blocks; only the most relevant blocks are
# fed to the local model to stay inside its context window.
DEFAULT_TOP_CHUNKS = 15

_METRIC_ORDER = (
    "Revenue",
    "Net Income",
    "Operating Cash Flow",
    "Free Cash Flow",
    "Total Debt",
    "Operating Margin",
)

_ALIASES = {
    "revenue": "Revenue",
    "total revenue": "Revenue",
    "net income": "Net Income",
    "net earnings": "Net Income",
    "operating cash flow": "Operating Cash Flow",
    "cash provided by operating activities": "Operating Cash Flow",
    "free cash flow": "Free Cash Flow",
    "total debt": "Total Debt",
    "operating margin": "Operating Margin",
}

# Keyword groups for deterministic chunk pre-filtering (markdown mode).
_KEYWORD_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "statements of operations",
        "summary of operations",
        "results of operations",
        "income statement",
        "total revenue",
        "net income",
        "operating income",
        "revenue",
    ),
    (
        "balance sheet",
        "total debt",
        "short-term debt",
        "long-term debt",
        "notes payable",
        "borrowings",
    ),
    (
        "cash flows",
        "cash flow",
        "operating activities",
        "investing activities",
        "capital expenditures",
        "property and equipment",
    ),
)
_ALL_KEYWORDS: tuple[str, ...] = tuple(kw for group in _KEYWORD_GROUPS for kw in group)

# Three targeted retrieval queries for pinecone mode.
_PINECONE_QUERIES: tuple[str, ...] = (
    "consolidated statements of operations total revenue net income operating income",
    "total debt short-term borrowings long-term debt notes payable balance sheet",
    "cash flows from operating activities capital expenditures purchases of property and equipment",
)

_SCALE_FACTORS = {"millions": 1e6, "billions": 1e9, "thousands": 1e3}
_EXPANDED_VALUE_GUARD = 1e8
_DISPLAY_SUFFIXES = {"M": "millions", "B": "billions", "K": "thousands"}


# -- data contract ----------------------------------------------------------
@dataclass
class Citation:
    """Where a KPI figure was found in the filing."""

    section: str | None = None
    page_number: int | None = None
    source_file: str | None = None
    chunk_id: str | None = None
    chunk_index: int | None = None
    quote: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CitationModel(BaseModel):
    """Citation as returned by the model; ``chunk_index`` maps into the context."""

    section: str | None = None
    page_number: int | None = None
    source_file: str | None = None
    chunk_id: str | None = None
    chunk_index: int | None = None
    quote: str | None = None


@dataclass
class KPI:
    """A normalized KPI record; ``value`` is canonical raw USD (or None)."""

    metric_name: str
    value: float | None
    unit: str | None = None
    period: str | None = None
    confidence: float | None = None
    ticker: str | None = None
    fiscal_year: int | None = None
    currency: str = "USD"
    derived: bool = False
    value_display: str | None = None
    scale: str | None = None
    citations: list[Citation] = field(default_factory=list)

    @property
    def source_page(self) -> int | None:
        """First citation's page number (Phase 8 ``kpis.source_page`` column)."""
        for citation in self.citations:
            if citation.page_number is not None:
                return citation.page_number
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "value": self.value,
            "unit": self.unit,
            "period": self.period,
            "confidence": self.confidence,
            "source_page": self.source_page,
            "ticker": self.ticker,
            "fiscal_year": self.fiscal_year,
            "currency": self.currency,
            "derived": self.derived,
            "value_display": self.value_display,
            "scale": self.scale,
            "citations": [c.to_dict() for c in self.citations],
        }


class KPIRecord(BaseModel):
    """One extracted KPI as returned by the model."""

    metric_name: str
    value: float | None = None
    unit: str | None = None
    period: str | None = None
    confidence: float | None = None
    value_display: str | None = None
    scale: str | None = None
    citations: list[CitationModel] = Field(default_factory=list)


class AuxiliaryMetrics(BaseModel):
    """Auxiliary figures used to derive missing KPIs (not part of the six)."""

    capital_expenditures: KPIRecord | None = None
    operating_income: KPIRecord | None = None


class KPIPayload(BaseModel):
    """Phase 7 structured KPI extraction payload."""

    kpis: list[KPIRecord] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    auxiliary: AuxiliaryMetrics = Field(default_factory=AuxiliaryMetrics)
    methodology: dict[str, str] = Field(default_factory=dict)


@dataclass
class KPIExtractionResult:
    """Full-record extraction result: the Phase-8-ready JSON contract."""

    ticker: str
    fiscal_year: int
    currency: str = "USD"
    period: str = ""
    source: str = "markdown"
    generated_at: str = ""
    kpis: list[KPI] = field(default_factory=list)
    auxiliary: dict[str, Any] = field(default_factory=dict)
    methodology: dict[str, str] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "fiscal_year": self.fiscal_year,
            "currency": self.currency,
            "period": self.period,
            "source": self.source,
            "generated_at": self.generated_at,
            "kpis": [kpi.to_dict() for kpi in self.kpis],
            "auxiliary": self.auxiliary,
            "methodology": self.methodology,
            "error": self.error,
        }


# -- normalization helpers (pure, unit-testable, no I/O) --------------------
def parse_displayed_value(display: str | None) -> tuple[float | None, str | None]:
    """Parse a displayed figure such as ``$94,930M``, ``$2.7B``, ``37.5%`` or ``(500)``.

    Returns ``(raw_number, detected_scale)``; the number is *not* scaled
    (``$2.7B`` -> ``(2.7, "billions")``). Parentheses mark a negative figure.
    """
    if display is None:
        return None, None
    text = str(display).strip()
    if not text:
        return None, None

    negative = text.startswith("(") and text.endswith(")")
    if negative:
        text = text[1:-1].strip()

    cleaned = (
        text.replace(",", "")
        .replace("$", "")
        .upper()
        .replace("USD", "")
        .strip()
    )
    scale: str | None = None
    if cleaned.endswith("%"):
        scale = "percent"
        cleaned = cleaned[:-1].strip()
    elif cleaned and cleaned[-1] in _DISPLAY_SUFFIXES:
        scale = _DISPLAY_SUFFIXES[cleaned[-1]]
        cleaned = cleaned[:-1].strip()

    try:
        value = float(cleaned)
    except ValueError:
        return None, None
    return (-value if negative else value), scale


def to_canonical(value: float | None, scale: str | None, metric_kind: str = "USD") -> float | None:
    """Normalize a reported figure to raw USD (or keep percent 0-100 as-is).

    Double-scaling guard: a figure that is already expanded
    (``abs(value) >= 1e8``) is returned unchanged even when a scale is set,
    so a model that echoes a raw number alongside ``scale="millions"`` is
    not multiplied a second time.
    """
    if value is None:
        return None
    if metric_kind != "USD":
        return float(value)
    factor = _SCALE_FACTORS.get(scale or "", 1.0)
    if factor > 1.0 and abs(value) >= _EXPANDED_VALUE_GUARD:
        return float(value)
    return float(value) * factor


def clamp_confidence(value: float | None) -> float:
    """Clamp a confidence to [0, 1]; missing or unparsable values become 0.0."""
    if value is None:
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number))


def _score_chunk(chunk: Any) -> int:
    """Deterministic relevance score of one chunk for KPI extraction context."""
    section = str(getattr(chunk, "section", "") or "").lower()
    text = str(getattr(chunk, "text", "") or "").lower()
    score = 0
    for group in _KEYWORD_GROUPS:
        for keyword in group:
            if keyword in section:
                score += 3
    score += min(sum(1 for keyword in _ALL_KEYWORDS if keyword in text), 5)
    if "|" in text:  # financial statements live in Markdown table blocks
        score += 2
    if "in millions" in text or "in thousands" in text or "in billions" in text:
        score += 1
    return score


def select_chunks(chunks: list[Any], top: int = DEFAULT_TOP_CHUNKS) -> list[Any]:
    """Deterministically select the ``top`` most KPI-relevant chunks.

    Chunks are ranked by keyword/section score (ties keep filing order), so
    the result is reproducible. When nothing scores, the first ``top`` chunks
    in filing order are used and the context is never empty.
    """
    if len(chunks) <= top:
        return list(chunks)
    ranked = sorted(enumerate(chunks), key=lambda pair: (-_score_chunk(pair[1]), pair[0]))
    return [chunk for _, chunk in ranked[:top]]


# -- derived metrics ---------------------------------------------------------
def _merge_citations(left: list[Citation], right: list[Citation]) -> list[Citation]:
    seen: set[tuple[Any, ...]] = set()
    merged: list[Citation] = []
    for citation in [*left, *right]:
        key = (citation.chunk_id, citation.chunk_index, citation.section, citation.page_number)
        if key in seen:
            continue
        seen.add(key)
        merged.append(citation)
    return merged


def derive_fcf(ocf: KPI | None, capex: KPI | None) -> KPI | None:
    """Free Cash Flow = Operating Cash Flow - Capital Expenditures."""
    if ocf is None or capex is None or ocf.value is None or capex.value is None:
        return None
    return KPI(
        metric_name="Free Cash Flow",
        value=ocf.value - capex.value,
        unit=ocf.unit or "USD",
        period=ocf.period,
        confidence=min(clamp_confidence(ocf.confidence), clamp_confidence(capex.confidence)),
        ticker=ocf.ticker,
        fiscal_year=ocf.fiscal_year,
        currency=ocf.currency,
        derived=True,
        value_display=f"({ocf.value_display or ocf.value}) - ({capex.value_display or capex.value})",
        scale=ocf.scale,
        citations=_merge_citations(ocf.citations, capex.citations),
    )


def derive_operating_margin(op_income: KPI | None, revenue: KPI | None) -> KPI | None:
    """Operating Margin = Operating Income / Revenue * 100 (percent)."""
    if (
        op_income is None
        or revenue is None
        or op_income.value is None
        or revenue.value is None
        or revenue.value == 0
    ):
        return None
    return KPI(
        metric_name="Operating Margin",
        value=op_income.value / revenue.value * 100.0,
        unit="percent",
        period=op_income.period,
        confidence=min(
            clamp_confidence(op_income.confidence), clamp_confidence(revenue.confidence)
        ),
        ticker=op_income.ticker,
        fiscal_year=op_income.fiscal_year,
        currency=op_income.currency,
        derived=True,
        value_display=f"({op_income.value_display or op_income.value}) / "
        f"({revenue.value_display or revenue.value}) * 100",
        scale="percent",
        citations=_merge_citations(op_income.citations, revenue.citations),
    )


# -- context building --------------------------------------------------------
@dataclass
class _ChunkView:
    """Uniform chunk shape over the chunker's ``Chunk`` and Pinecone metadata."""

    chunk_id: str | None
    section: str | None
    page_number: int | None
    text: str
    source_file: str | None = None


def _build_context(chunks: list[Any]) -> str:
    """Join chunks as ``[i] section (page N)`` blocks for the LLM context."""
    parts: list[str] = []
    for index, chunk in enumerate(chunks):
        section = getattr(chunk, "section", None) or ""
        page = getattr(chunk, "page_number", None)
        header = f"[{index}] {section}" + (f" (page {page})" if page is not None else "")
        parts.append(f"{header}\n{getattr(chunk, 'text', '')}")
    return "\n\n".join(parts)


def _build_prompt(
    text: str,
    ticker: str | None = None,
    fiscal_year: int | None = None,
    indexed_context: bool = False,
) -> str:
    scope = f" for ticker {str(ticker).upper()}" if ticker else ""
    year = f" for fiscal year {fiscal_year}" if fiscal_year is not None else ""
    citation_rule = (
        "Cite each figure with its context-block label: chunk_index is the [i] "
        "prefix of the block containing the figure, plus section and page_number.\n"
        if indexed_context
        else ""
    )
    return (
        f"Extract financial KPIs from the SEC 10-K filing text{scope}{year}.\n"
        "Return a single JSON object with these keys:\n"
        '- "kpis": one entry for each of exactly these metric_name values: '
        + ", ".join(_METRIC_ORDER)
        + '. Each entry: {"metric_name", "value" (the number as printed in the filing, '
        'or null when not reported), "value_display" (the figure exactly as printed, '
        'e.g. "94,930" or "$2.7B"), "unit" ("USD" for currency, "percent" for margins), '
        '"period" (e.g. "FY2024"), "confidence" (0.0-1.0), '
        '"scale" ("millions" | "billions" | "thousands" | "percent" | "unspecified"), '
        '"citations": [{"chunk_index", "section", "page_number"}]}\n'
        '- "auxiliary": {"capital_expenditures": {...same entry shape...}, '
        '"operating_income": {...same entry shape...}} '
        "(auxiliary figures support deriving Free Cash Flow and Operating Margin)\n"
        '- "methodology": {"<metric_name>": "<note>"} for any assumptions you make\n'
        '- "citations": ["..."] any extra source references\n'
        "Rules: use the units stated by the filing's tables (e.g. 'in millions'); "
        "when a table states its units once, apply them to every row in that table.\n"
        + citation_rule
        + "Report only figures that appear in the filing. Set value to null and "
        "confidence to 0.0 for anything not reported; never invent or estimate numbers.\n\n"
        f"Filing text:\n---\n{text}\n---\n"
    )


# -- post-processing ---------------------------------------------------------
def _canonical_name(metric_name: str) -> str | None:
    normalized = " ".join(re.sub(r"[^a-z0-9 ]", " ", str(metric_name).lower()).split())
    if normalized in _ALIASES:
        return _ALIASES[normalized]
    for name in _METRIC_ORDER:
        if normalized == name.lower():
            return name
    return None


def _metric_kind(metric_name: str) -> str:
    return "percent" if metric_name == "Operating Margin" else "USD"


def _has_reported_value(record: KPIRecord | None) -> bool:
    if record is None:
        return False
    if record.value is not None:
        return True
    stem, _ = parse_displayed_value(record.value_display)
    return stem is not None


def _map_citations(
    items: list[CitationModel] | None, chunks: list[Any] | None
) -> list[Citation]:
    """Translate model citations into :class:`Citation`, resolving chunk ids."""
    out: list[Citation] = []
    for item in items or []:
        chunk = None
        if chunks and item.chunk_index is not None and 0 <= item.chunk_index < len(chunks):
            chunk = chunks[item.chunk_index]
        out.append(
            Citation(
                section=item.section if item.section is not None else getattr(chunk, "section", None),
                page_number=(
                    item.page_number
                    if item.page_number is not None
                    else getattr(chunk, "page_number", None)
                ),
                source_file=(
                    getattr(chunk, "source_file", None) if chunk is not None else item.source_file
                ),
                chunk_id=(getattr(chunk, "chunk_id", None) if chunk is not None else item.chunk_id),
                chunk_index=item.chunk_index,
                quote=item.quote,
            )
        )
    return out


def _normalize_record(record: KPIRecord, name: str | None) -> tuple[float | None, str | None, str | None, float]:
    """Return ``(canonical_value, scale, unit, confidence)`` for a model record.

    The numeric stem parsed from ``value_display`` is preferred over the bare
    ``value`` when available; ``to_canonical`` then applies the double-scaling
    guard, so pre-expanded numbers are never multiplied again.
    """
    kind = _metric_kind(name or record.metric_name)
    stem, stem_scale = parse_displayed_value(record.value_display)
    scale = record.scale or stem_scale
    if stem is not None:
        value = to_canonical(stem, scale, kind)
    elif record.value is not None:
        value = to_canonical(record.value, scale, kind)
    else:
        value = None
    confidence = 0.0 if value is None else clamp_confidence(record.confidence)
    unit = record.unit or ("percent" if kind == "percent" else "USD")
    return value, scale, unit, confidence


def _build_kpi(
    name: str,
    record: KPIRecord | None,
    chunks: list[Any] | None,
    ticker: str | None,
    fiscal_year: int | None,
    period: str | None,
) -> KPI:
    if record is None:
        return KPI(
            metric_name=name,
            value=None,
            unit="percent" if _metric_kind(name) == "percent" else "USD",
            period=period,
            confidence=0.0,
            ticker=ticker,
            fiscal_year=fiscal_year,
        )
    value, scale, unit, confidence = _normalize_record(record, name)
    return KPI(
        metric_name=name,
        value=value,
        unit=unit,
        period=record.period or period,
        confidence=confidence,
        ticker=ticker,
        fiscal_year=fiscal_year,
        currency="USD",
        value_display=record.value_display,
        scale=scale,
        citations=_map_citations(record.citations, chunks),
    )


def _post_process(
    payload: KPIPayload,
    ticker: str | None,
    fiscal_year: int | None,
    chunks: list[Any] | None,
) -> tuple[list[KPI], dict[str, Any], dict[str, str]]:
    period = f"FY{fiscal_year}" if fiscal_year is not None else None
    records: dict[str, KPIRecord] = {}
    for record in payload.kpis:
        name = _canonical_name(record.metric_name)
        if name is not None and name not in records:
            records[name] = record

    auxiliary = payload.auxiliary or AuxiliaryMetrics()
    capex_rec = auxiliary.capital_expenditures
    op_income_rec = auxiliary.operating_income

    ocf_kpi = _build_kpi(
        "Operating Cash Flow", records.get("Operating Cash Flow"), chunks, ticker, fiscal_year, period
    )
    revenue_kpi = _build_kpi("Revenue", records.get("Revenue"), chunks, ticker, fiscal_year, period)
    capex_kpi = (
        _build_kpi("Capital Expenditures", capex_rec, chunks, ticker, fiscal_year, period)
        if capex_rec is not None
        else None
    )
    op_income_kpi = (
        _build_kpi("Operating Income", op_income_rec, chunks, ticker, fiscal_year, period)
        if op_income_rec is not None
        else None
    )

    auxiliary_out: dict[str, Any] = {}
    for key, record in (("capital_expenditures", capex_rec), ("operating_income", op_income_rec)):
        if record is None:
            continue
        value, scale, unit, confidence = _normalize_record(
            record, "Capital Expenditures" if key == "capital_expenditures" else "Operating Income"
        )
        auxiliary_out[key] = {
            "metric_name": record.metric_name,
            "value": value,
            "value_display": record.value_display,
            "unit": unit,
            "scale": scale,
            "confidence": confidence,
        }

    methodology: dict[str, str] = dict(payload.methodology or {})
    kpis: dict[str, KPI] = {
        name: _build_kpi(name, records.get(name), chunks, ticker, fiscal_year, period)
        for name in _METRIC_ORDER
    }

    if not _has_reported_value(records.get("Free Cash Flow")):
        derived = derive_fcf(ocf_kpi, capex_kpi)
        if derived is not None:
            kpis["Free Cash Flow"] = derived
            methodology["Free Cash Flow"] = (
                "Derived: Operating Cash Flow - Capital Expenditures "
                "(not directly reported in the filing)."
            )

    if not _has_reported_value(records.get("Operating Margin")):
        derived = derive_operating_margin(op_income_kpi, revenue_kpi)
        if derived is not None:
            kpis["Operating Margin"] = derived
            methodology["Operating Margin"] = (
                "Derived: Operating Income / Revenue * 100 "
                "(not directly reported in the filing)."
            )

    return [kpis[name] for name in _METRIC_ORDER], auxiliary_out, methodology


# -- orchestrator-facing helpers --------------------------------------------
def locate_markdown(
    ticker: str, fiscal_year: int, input_dir: str | Path = Path("data") / "markdown"
) -> Path | None:
    """Find the filing Markdown for a ``(ticker, fiscal_year)`` target.

    Scans ``input_dir/*.md`` via ``parse_entity_metadata`` so both the
    ``{COMPANY}_{YEAR}.md`` and ``{TICKER}_{YEAR}_10K.md`` conventions match.
    """
    # Lazy chunking import: keeps this module import-safe and documents the
    # Phase-7 cross-layer deviation (extraction -> chunking).
    from chunking.semantic_chunker import parse_entity_metadata

    directory = Path(input_dir)
    if not directory.is_dir():
        return None
    for path in sorted(directory.glob("*.md")):
        meta = parse_entity_metadata(path)
        if (
            meta
            and str(meta["ticker"]).upper() == str(ticker).upper()
            and int(meta["fiscal_year"]) == int(fiscal_year)
        ):
            return path
    return None


# -- extractor ---------------------------------------------------------------
class KPIExtractor:
    """Extract KPIs from a text slice using a structured LLM call (local Ollama)."""

    def __init__(self, llm: OllamaLLMClient | None = None, max_tokens: int | None = None) -> None:
        self._llm = llm
        self._max_tokens = max_tokens or DEFAULT_EXTRACT_MAX_TOKENS

    # -- direct mode ---------------------------------------------------------
    def extract(
        self,
        text: str,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        chunks: list[Any] | None = None,
    ) -> list[KPI]:
        """Extract KPIs from ``text``; ``chunks`` (optional) maps citation indices.

        With ``fiscal_year`` given, returns the full six-KPI record (missing
        metrics as ``value=None``). Without it, returns found-only KPIs (the
        API path): never a ``None`` value.
        """
        kpis, _auxiliary, _methodology = self._extract_payload(text, ticker, fiscal_year, chunks)
        if fiscal_year is None:
            return [kpi for kpi in kpis if kpi.value is not None]
        return kpis

    def _extract_payload(
        self,
        text: str,
        ticker: str | None,
        fiscal_year: int | None,
        chunks: list[Any] | None,
    ) -> tuple[list[KPI], dict[str, Any], dict[str, str]]:
        llm = self._llm or OllamaLLMClient()
        payload = llm.generate_structured(
            _build_prompt(text, ticker, fiscal_year, indexed_context=chunks is not None),
            schema=KPIPayload,
            system=_SYSTEM,
            max_tokens=self._max_tokens,
        )
        return _post_process(payload, ticker, fiscal_year, chunks)

    # -- filing modes --------------------------------------------------------
    def extract_for_filing(
        self,
        ticker: str,
        fiscal_year: int,
        source: str = "markdown",
        store: Any | None = None,
        chunker: Any | None = None,
        top_k: int = 6,
        top_chunks: int = DEFAULT_TOP_CHUNKS,
        input_dir: str | Path = Path("data") / "markdown",
    ) -> KPIExtractionResult:
        """Run full-record KPI extraction for one ``(ticker, fiscal_year)`` filing.

        Markdown mode chunks the filing and feeds only the pre-filtered top
        chunks to the model; pinecone mode runs three targeted similarity
        queries. Failures are recorded on the result, never raised.
        """
        ticker = str(ticker).upper()
        fiscal_year = int(fiscal_year)
        result = KPIExtractionResult(
            ticker=ticker,
            fiscal_year=fiscal_year,
            period=f"FY{fiscal_year}",
            source=source,
            generated_at=datetime.now(timezone.utc).isoformat(),
        )
        try:
            if source == "markdown":
                context, views = self._markdown_context(
                    ticker, fiscal_year, chunker, top_chunks, Path(input_dir)
                )
            elif source == "pinecone":
                context, views = self._pinecone_context(
                    ticker, fiscal_year, store, top_k, top_chunks
                )
            else:
                result.error = f"unknown source {source!r} (expected 'markdown' or 'pinecone')"
                return result
            if not context.strip():
                result.error = f"no extraction context available for {ticker} FY{fiscal_year} ({source})"
                return result
            kpis, auxiliary, methodology = self._extract_payload(context, ticker, fiscal_year, views)
            result.kpis = kpis
            result.auxiliary = auxiliary
            result.methodology = methodology
        except Exception as err:  # noqa: BLE001 - record the error, keep the batch running
            logger.error("KPI extraction failed for %s FY%d: %s", ticker, fiscal_year, err)
            result.error = str(err)
        return result

    def _markdown_context(
        self,
        ticker: str,
        fiscal_year: int,
        chunker: Any | None,
        top_chunks: int,
        input_dir: Path,
    ) -> tuple[str, list[Any]]:
        if chunker is None:
            # Documented Phase-7 deviation: extraction reaches the chunking
            # layer lazily and defaults to deterministic windowed chunking
            # (explicit embedder=None) so no extra embedding calls occur.
            from chunking.semantic_chunker import SemanticChunker

            chunker = SemanticChunker(embedder=None)
        path = locate_markdown(ticker, fiscal_year, input_dir)
        if path is None:
            raise FileNotFoundError(
                f"no Markdown filing found for {ticker} FY{fiscal_year} in '{input_dir}'"
            )
        _entity, chunks = chunker.chunk_file(path)
        selected = select_chunks(chunks, top_chunks)
        views = [
            _ChunkView(chunk.chunk_id, chunk.section, chunk.page_number, chunk.text, path.name)
            for chunk in selected
        ]
        return _build_context(views), views

    def _pinecone_context(
        self, ticker: str, fiscal_year: int, store: Any | None, top_k: int, top_chunks: int
    ) -> tuple[str, list[Any]]:
        # Documented Phase-7 deviation: lazy import keeps this module
        # import-safe without the Pinecone SDK installed.
        from vectorstore.pinecone_store import PineconeStore

        store = store or PineconeStore()
        retrieved: list[Any] = []
        for query in _PINECONE_QUERIES:
            retrieved.extend(
                store.similarity_search(query, top_k=top_k, ticker=ticker, fiscal_year=fiscal_year)
            )

        # Dedupe by the chunk identity Pinecone metadata carries (the record
        # id, i.e. chunk_id, is not in the metadata payload).
        seen: set[tuple[Any, ...]] = set()
        unique: list[Any] = []
        for item in retrieved:
            meta = item.metadata or {}
            key = (
                meta.get("section"),
                meta.get("chunk_index"),
                meta.get("page_number"),
                str(meta.get("text", item.text or ""))[:120],
            )
            if key in seen:
                continue
            seen.add(key)
            unique.append(item)
        unique.sort(key=lambda item: -item.score)
        selected = unique[:top_chunks]

        views: list[_ChunkView] = []
        for item in selected:
            meta = item.metadata or {}
            views.append(
                _ChunkView(
                    chunk_id=None,
                    section=meta.get("section"),
                    page_number=meta.get("page_number"),
                    text=item.text or "",
                    source_file=meta.get("document") or meta.get("source_file"),
                )
            )
        return _build_context(views), views
