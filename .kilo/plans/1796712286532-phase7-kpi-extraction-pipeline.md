# Phase 7 Plan — Structured Financial KPI Extraction Pipeline (Revised)

## Context

Phase 7 turns ingested filings into normalized, validated KPI records for `TSLA`, `AAPL`, `MSFT` (and any ingested `(ticker, fiscal_year)`), using **local Ollama only** (`OllamaLLMClient` / `qwen3.5:4b` for extraction, `PineconeStore` + `OllamaEmbedder` for retrieval mode). Output is a clean JSON data contract ready for Phase 8 (Azure SQL `kpis` table: `metric_name, value, unit, period, source_page, confidence` — see `backend/database/azure_sql.py:insert_kpis`).

**Repo facts (verified):**
- `backend/extraction/kpi_extractor.py` currently: `KPI` dataclass (`metric_name, value: float, unit, period, confidence` + `to_dict()`), `KPIRecord(BaseModel)` (`metric_name, value: float, unit, period, confidence`), `KPIPayload(BaseModel)` (`kpis: list[KPIRecord]`, `citations: list[str]`), `KPIExtractor(llm).extract(text, ticker)` via `llm.generate_structured(prompt, schema=KPIPayload, system=_SYSTEM)`. All LLM work already runs on `OllamaLLMClient`.
- `OllamaLLMClient.generate_structured(user_prompt, *, schema, system, temperature, max_tokens, model)` **already accepts `max_tokens`** (`backend/llm/ollama_llm.py:390-434`); when omitted it falls back to `self.max_tokens` (env `OLLAMA_LLM_MAX_TOKENS`, default **1024**). Adjustment 3 therefore requires **no change to the LLM client** — only the extractor passes an explicit `max_tokens` override.
- **Consumer to stay compatible with:** `backend/api/routes/documents.py:43-58,72-81` builds `KPIModel(metric_name=k.metric_name, value=k.value, unit=k.unit, period=k.period, confidence=k.confidence)` and passes `[k.to_dict()]` to `db.insert_kpis`. `KPIModel.value` is `float` (required) in `api/schemas.py`.
- `PineconeStore.similarity_search(text, top_k=5, ticker=None, fiscal_year=None, namespace=None, embedder=None) -> list[RetrievedChunk]` exists (Phase 6); `RetrievedChunk(text, score, metadata)`. Note the **live index is document-schema**, so Pinecone mode will raise `PineconeConfigError` until it's recreated; markdown mode must be fully independent of Pinecone.
- `data/markdown/` holds `APPLE_2024.md`, `MICROSOFT_2024.md`, `TESLA_2024.md` (250+ chunks each when chunked); `chunking.semantic_chunker.parse_entity_metadata` maps them to ticker/fiscal_year (`MICROSOFT_2024` → MSFT/2024); `SemanticChunker.chunk_file(path) -> (entity, list[Chunk])` is injectable and degrades to deterministic windowed chunking when Ollama embeddings are unavailable; table blocks are emitted whole (never split). `Chunk` has `chunk_id, company, ticker, fiscal_year, section, page_number, text, chunk_index` + `as_record()`.
- `data/extracted_kpis/` does not exist yet. `OLLAMA_DISABLE_THINKING=true` is the default.
- Guardrail: `extraction/` is a leaf layer (`extraction → database`); importing `vectorstore` is a **documented deviation for this phase** (same pattern as `ingestion/ingest_pinecone.py` in Phase 6) — Pinecone imports must be **lazy (inside the function)** to keep the module import-safe without Pinecone installed. Note it in the commit message.
- Tests: pytest with dependency-injected fakes (see `tests/test_pinecone_store.py` fakes), `tests/conftest.py` already makes `backend/` importable; live tests `skipif`-gated on Ollama reachability.

## Mandatory adjustments (applied in this revision)

1. **Section/Keyword Pre-Filtering in Markdown Mode (Critical):** full 10-K files are 250+ chunks and overflow `qwen3.5:4b`'s context. `extract_for_filing(..., source="markdown")` must chunk the file, then score and select the top relevant chunks (default top-15) before calling `extract()`, keeping citations (`section`, `page_number`, `chunk_id`) intact.
2. **Prevent Double-Scaling in `to_canonical`:** guard against the model returning an already-expanded number alongside `scale="millions"/"billions"`. Prefer the numeric stem parsed from `value_display` when available; do **not** multiply by `1e6`/`1e9` when `abs(value) >= 1e8` for USD currency metrics.
3. **Override `max_tokens` for Structured Extraction:** `KPIExtractor` calls `llm.generate_structured(..., max_tokens=2048)` (module constant, configurable) so full 6-KPI + auxiliary + citation payloads never truncate under the client default of 1024.

## Decisions

- **Pre-filter design (deterministic keyword/section scoring, no extra embedding calls):** after `chunk_file`, score each `Chunk`: section-title matches against three keyword groups (operations / balance sheet / cash flows) worth 3 points each; keyword hits in `chunk.text` worth 1 point each (capped); chunks containing Markdown table rows get +2 (financial statements live in table blocks). Take top `top_chunks` (default **15**, `extract_for_filing` parameter) by score, ties broken by `chunk_index`. If no chunk scores > 0, fall back to the first `top_chunks` chunks by index. Selected chunks are concatenated with `[i] section/page` headers as the extraction context, and passed to `extract(text, ticker, fiscal_year, chunks=selected)` so citations map to real `chunk_id`s.
  - Keyword groups (module constants):
    - **operations:** `statements of operations`, `income statement`, `total revenue`, `net income`, `operating income`, `revenue`
    - **balance:** `balance sheet`, `total debt`, `short-term debt`, `long-term debt`, `notes payable`, `borrowings`
    - **cash flows:** `cash flows`, `operating activities`, `investing activities`, `capital expenditures`, `purchases of property and equipment`
- **Canonical numeric scale:** currency KPIs normalize to **raw USD** (`millions` → ×1e6, `billions` → ×1e9, `thousands` → ×1e3); `Operating Margin` in **percent** (0–100). Keep the original display (`value_display`, e.g. `"$94.9B"`) and the reported scale alongside.
- **Double-scaling guard in `to_canonical` (adjustment 2):** for USD currency metrics, if the scale factor > 1 and `abs(value) >= 1e8`, return `value` unchanged (model already returned an expanded number). When `value_display` is present, **prefer** `parse_displayed_value(value_display)` for the numeric stem + detected scale, then apply `to_canonical` to that stem; the same `>= 1e8` guard applies, so a pre-expanded stem is not re-multiplied.
- **`KPI.value` becomes `float | None`** (missing metric → `None` + `confidence 0.0`); one-line compat filter in `documents.py` so the API response model (`KPIModel.value: float`) never receives `None`.
- **Derived metrics:** FCF = Operating Cash Flow − CapEx; Operating Margin = Operating Income / Revenue × 100 (only when the filing doesn't report them directly). `derived=True` + methodology note; confidence = min(component confidences).
- **Auxiliary metrics** (`capital_expenditures`, `operating_income`) are requested at the payload level for derivation, not part of the 6 KPIs.
- **Output contract:** `data/extracted_kpis/{TICKER}_{FISCAL_YEAR}_kpis.json` (gitignored like `data/markdown/`, dir kept with `.gitkeep`), JSON also available on stdout via `--json`.

## File changes

### 1. `backend/extraction/kpi_extractor.py` (EXTEND — preserve existing names/behavior)
- **New `Citation` dataclass:** `section: str|None, page_number: int|None, source_file: str|None, chunk_id: str|None, quote: str|None`; `to_dict()`.
- **Extend `KPIRecord`** (backward-compatible, all new fields optional/defaulted): `value: float | None`, `value_display: str|None`, `scale: str|None` (`millions|billions|thousands|percent|unspecified`), `confidence: float|None`, `citations: list[CitationModel]` (Pydantic mirror of `Citation`). Keep `KPIPayload.kpis` + `KPIPayload.citations`; add `auxiliary: AuxiliaryMetrics` (pydantic: `capital_expenditures: KPIRecord|None`, `operating_income: KPIRecord|None`) and `methodology: dict[str,str]` (defaults empty).
- **Extend `KPI` dataclass** (existing fields unchanged, new ones defaulted): `value: float | None`, `ticker: str|None`, `fiscal_year: int|None`, `currency: str = "USD"`, `derived: bool = False`, `value_display: str|None`, `scale: str|None`, `citations: list[Citation] = []`. `to_dict()` adds `source_page` (first citation's page — matches Phase 8 DB column), `derived`, `currency`, `ticker`, `fiscal_year`, `value_display`, `scale`, `citations`; existing keys kept.
- **Pure normalization helpers** (unit-testable, no I/O):
  - `parse_displayed_value(display: str|None) -> tuple[float|None, str|None]` — regex-parse `$1,234M` / `1.2B` / `37.5%` / `(500)` (parentheses = negative), returning raw number + detected scale.
  - `to_canonical(value: float|None, scale: str|None, metric_kind: str) -> float|None` — apply scale factor for `USD` metrics; percent stays as-is (0–100); **guard:** skip multiplying when the factor > 1 and `abs(value) >= 1e8` (pre-expanded number, adjustment 2).
  - `clamp_confidence(v) -> float` — clamp to [0,1]; missing → 0.0.
  - `derive_fcf(ocf, capex, ...) -> KPI|None` and `derive_operating_margin(op_income, revenue, ...) -> KPI|None` — `derived=True`, `value_display` formula note, `methodology` text, confidence = min of inputs.
- **Chunk pre-filter helpers (adjustment 1):** module constants for the three keyword groups + `_score_chunk(chunk) -> int` + `select_chunks(chunks: list[Chunk], top: int = 15) -> list[Chunk]` (pure, deterministic, index-ordered fallback). Score against `Chunk` dataclass fields (`section`, `text`, `chunk_index`) only, so no `chunking` import is needed in `kpi_extractor.py`; `SemanticChunker` is always injected via the `chunker=` parameter (defaulted in `run_kpi_extraction.py`, the orchestrator layer where cross-module use is permitted), keeping `extraction/` import-safe.
- **Prompt (6 KPIs):** `_build_prompt` rewritten to request exactly: `Revenue, Net Income, Operating Cash Flow, Free Cash Flow, Total Debt, Operating Margin` plus auxiliary `capital_expenditures` + `operating_income`, each with `value_display`, `scale`, `confidence`, and citations (`section`, `page_number`, `chunk_id` when given). Instruct: report what the filing says; use the table's stated units when a scale is declared once for a whole table; omit (null) what it doesn't say; never invent numbers.
- **Extend `KPIExtractor`:**
  - `__init__(self, llm=None, max_tokens: int | None = None)` — stores `self._max_tokens = max_tokens or DEFAULT_EXTRACT_MAX_TOKENS` where `DEFAULT_EXTRACT_MAX_TOKENS = 2048` (adjustment 3; existing `__init__(llm=None)` signature stays source-compatible).
  - `extract(text, ticker=None, fiscal_year=None, chunks=None)` — direct mode: same LLM call **with `max_tokens=self._max_tokens` passed to `generate_structured`**, then post-process: prefer `value_display` stem when present, canonical values (with the `>=1e8` guard), derived FCF/margin, missing → `value=None, confidence=0.0`, clamp confidence, attach citations (chunk section/page/chunk_id when `chunks` provided). Returns `list[KPI]` (all 6, including missing-as-None when `fiscal_year` given — the "full record" mode; without `fiscal_year` keep current found-only behavior for the API path).
  - NEW `extract_for_filing(ticker, fiscal_year, source="markdown"|"pinecone", store=None, chunker=None, llm=None, top_k=6, top_chunks=15) -> KPIExtractionResult` (dataclass: `ticker, fiscal_year, currency, period="FY{year}", source, generated_at, kpis: list[KPI], auxiliary: dict, methodology: dict, error: str|None`; `to_dict()` = the Phase-8-ready JSON contract).
    - `markdown`: locate `data/markdown/{NAME}_{YEAR}.md` (+ `_10K` variant) via filename scan + `parse_entity_metadata`, chunk with the injected `chunker.chunk_file` (`run_extraction` injects `SemanticChunker`; markdown source without a chunker raises a clear error recorded in `KPIExtractionResult.error`), **score + select top `top_chunks`** via `select_chunks`, build the extraction context from the selected chunks only, extract.
    - `pinecone` (documented guardrail deviation; **lazy import** of `PineconeStore` inside the method): 3 targeted `similarity_search` queries (module constants): operations ("consolidated statements of operations total revenue net income operating income"), balance sheet ("total debt short-term borrowings long-term debt notes payable"), cash flows ("cash flows from operating activities capital expenditures purchases of property and equipment"), each `top_k` filtered by `ticker`/`fiscal_year`; dedupe by `chunk_id` (metadata), order by score, **cap at `top_chunks`**, concatenate chunk texts (with `[i] section/page` headers) as the extraction context; citations from `RetrievedChunk.metadata`.
- Keep `_SYSTEM`, `KPIPayload`, `KPIRecord`, `KPIExtractor.__init__(llm=None)` (now with optional `max_tokens`) signatures intact.

### 2. `backend/extraction/run_kpi_extraction.py` (NEW — orchestrator + CLI)
- `discover_targets(input_dir=Path("data/markdown"), tickers=None, fiscal_year=None) -> list[(ticker, fiscal_year)]` — from `parse_entity_metadata` over `*.md` (same convention as `ingest_pinecone`); when no tickers given, restrict to spec targets `TSLA/AAPL/MSFT` when present.
- `run_extraction(tickers, fiscal_year, source="markdown", dry_run=False, out_dir=Path("data/extracted_kpis"), top_chunks=15) -> ExtractionSummary`: per-target `KPIExtractor(...).extract_for_filing(...)`; `dry_run=True` resolves targets + (markdown mode) chunks + pre-filter, logs total-chunk vs selected-chunk counts, makes **no LLM calls and writes nothing**; failures isolated per target (`failed: [{ticker, fiscal_year, error}]`), matching `ingest_pinecone`'s `IngestSummary` pattern.
- Output: one JSON file per target `{out_dir}/{TICKER}_{YEAR}_kpis.json` (content = `KPIExtractionResult.to_dict()`); `--json` prints the combined list to stdout instead; `--limit N` optional.
- `main()` CLI: `--ticker` (repeatable), `--fiscal-year`, `--source [pinecone|markdown]` (default `markdown`), `--dry-run`, `--json`, `--out-dir`, `--limit`, `--top-chunks` (default 15); JSON summary to stdout (same style as `ingest_pinecone`/`semantic_chunker` CLIs).

### 3. `data/extracted_kpis/.gitkeep` (NEW) + `.gitignore`
- Add `data/extracted_kpis/*` (keep `.gitkeep`), mirroring the `data/markdown/` pattern; generated JSON never committed.

### 4. `backend/api/routes/documents.py` (MINIMAL compat edit)
- Filter `value is None` KPIs before building `KPIModel` (and before `db.insert_kpis`) so the Phase-10 API contract (`KPIModel.value: float`) stays valid. No other API changes.

### 5. `tests/test_kpi_extractor.py` (NEW)
- Fakes: `FakeLLM` (scripted `generate_structured`/`extract_json` returning `KPIPayload` from canned JSON — covers all 6 KPIs + auxiliaries; **records kwargs** so tests assert `max_tokens=2048` is passed, adjustment 3), `FakeStore` (records `similarity_search` calls, returns canned `RetrievedChunk`s with metadata), sample 10-K excerpt constants (Statements of Operations / Balance Sheet / Cash Flows with realistic tables, `in millions`, parenthesized negatives, one figure `in billions`).
- Cases:
  - All 6 KPIs extracted with citations (section/page/chunk) preserved from markdown chunks.
  - **Markdown pre-filter (adjustment 1):** `select_chunks` returns ≤ `top_chunks` chunks, always includes highest-scoring table chunks from the three groups, is deterministic; `extract_for_filing` markdown mode passes only the selected chunks to `extract` (assert context/`chunks` list length ≤ 15 on a >15-chunk sample); index-ordered fallback when no keyword hits.
  - **Scale normalization + double-scaling guard (adjustment 2):** `94,930` millions → 94_930_000_000; `2.7B` → 2_700_000_000; `37.5%` → 37.5 (unit `percent`); `(1,234)` → negative; **`to_canonical(94_930_000_000, "millions", "USD") == 94_930_000_000` (no multiply)**; `value_display="$94,930M"` + `value=94930` → stem path yields 94_930_000_000; pre-expanded `value=94930000000` + `scale="billions"` → unchanged.
  - **`max_tokens` override (adjustment 3):** `FakeLLM` receives `max_tokens=2048` from `KPIExtractor.extract`; `KPIExtractor(llm=fake, max_tokens=4096)` overrides to 4096.
  - Derived FCF (OCF − CapEx) marked `derived=True` + methodology note; derived Operating Margin when not stated; non-derived when filing reports it.
  - Missing metric → `value=None, confidence=0.0`, no hallucinated numbers (FakeLLM omits the metric).
  - Confidence clamping (LLM returns 1.5 → 1.0).
  - Pinecone mode: 3 targeted queries issued with `ticker`/`fiscal_year` filters, dedupe by `chunk_id`, context capped at `top_chunks`, citations from metadata; `store` failure → `KPIExtractionResult.error` (no crash).
  - `extract_for_filing` markdown mode on `tmp_path` sample file (uses `parse_entity_metadata` naming `MSFT_2024.md`).
  - `KPI.to_dict()` contains all Phase-8 keys (`metric_name, value, unit, period, source_page, confidence`, plus new ones) and is accepted shape by `AzureSQL.insert_kpis` param mapping (assert key presence, no DB call).
  - CLI/orchestrator: `run_extraction` dry-run writes nothing (no files, no LLM calls, reports selected/total chunk counts); real run (fakes) writes one JSON per target with the full contract; `--json`/stdout path via `main()` with monkeypatched argv (pattern from `test_ingest_pinecone`).
- Live smoke (gated, `skipif` like `test_ollama_llm.py._ollama_reachable`): real `OllamaLLMClient` + markdown mode on a small realistic 10-K excerpt (no Pinecone, no files written) → assert ≥4 of 6 KPIs non-None, `value_display` present, confidence in [0,1].

### 6. Docs (minimal)
- `README.md` layout: `data/` line gains `extracted_kpis/` (gitignored, `.gitkeep`); Phase 7 row already correct ("local Ollama").
- `AGENTS.md`: no change needed (Phase 7 already "KPI extraction (local Ollama)").
- No PRD changes; **do not implement Phase 8** (no DB writes, no `azure_sql` changes).

## Out of scope
- Phase 8 Azure SQL ingestion (JSON files are the hand-off; `to_dict()` already aligns with `insert_kpis` columns).
- Pinecone document-schema fix (Phase 6 finding) — Pinecone mode degrades to a recorded error until the index is recreated; markdown mode is the default.
- Multi-year / quarterly KPIs, non-USD currencies, and ticker lists beyond what's discovered.
- Changing `OllamaLLMClient` defaults (the 1024 default stays; the extractor explicitly overrides per call).

## Execution order
1. Extend `kpi_extractor.py` (types + normalization + double-scaling guard + pre-filter + prompt + two modes + `max_tokens` override).
2. `run_kpi_extraction.py` orchestrator/CLI + `data/extracted_kpis/.gitkeep` + `.gitignore`.
3. `documents.py` one-line None-filter.
4. Tests.
5. Verify.

## Verification
- `python -m compileall backend tests` clean.
- `.venv/bin/python -m pytest tests -q` all green (live smoke runs — Ollama is up; Pinecone live stays skipped, no new dependency on it).
- CLI demo on real data: `cd backend && ../.venv/bin/python -m extraction.run_kpi_extraction --ticker MSFT --fiscal-year 2024 --dry-run` → targets resolved, selected-chunk count reported (e.g. `15/283`), 0 LLM calls, clean summary; then a real run (markdown source) writes `data/extracted_kpis/MSFT_2024_kpis.json` (show a snippet in the report).
- `grep -ri "azure_openai\|AZURE_OPENAI" backend/ tests/` → zero hits (regression).
- `git status`: no `.env` touched, no generated JSON staged (gitignored).

## Risks / notes
- `qwen3.5:4b` is small: extraction accuracy on dense tables is imperfect — mitigations: section-targeted pre-filtered context (top ~15 chunks, not whole filing), explicit "omit rather than invent" instruction, confidence gating, derived-metric cross-checks, `max_tokens=2048` so structured payloads don't truncate. Live smoke asserts structure + a few known values, not perfection.
- Double-scaling: the model may echo an already-expanded number with `scale="millions"` — mitigated by the `value_display`-stem preference and the `abs(value) >= 1e8` guard in `to_canonical`; if scale is missing entirely, keep the displayed number and mark `scale="unspecified"` (no silent ×1e6).
- Pre-filter keyword scoring can miss filers with unusual section naming; the index-ordered fallback guarantees non-empty context, and the pinecone path (3 targeted queries) remains the alternate retrieval mode.
- `KPI.value` Optional-ness: only `documents.py` consumes `KPI` today; the filter edit keeps it sound. `insert_kpis` (Phase 8) will receive `None`-free rows from the filtered route; standalone JSON files may contain `value: null` by design.
