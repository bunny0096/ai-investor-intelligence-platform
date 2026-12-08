# Phase 7 Plan — Structured Financial KPI Extraction Pipeline

## Context

Phase 7 turns ingested filings into normalized, validated KPI records for `TSLA`, `AAPL`, `MSFT` (and any ingested `(ticker, fiscal_year)`), using **local Ollama only** (`OllamaLLMClient` / `qwen3.5:4b` for extraction, `PineconeStore` + `OllamaEmbedder` for retrieval mode). Output is a clean JSON data contract ready for Phase 8 (Azure SQL `kpis` table: `metric_name, value, unit, period, source_page, confidence` — see `backend/database/azure_sql.py:insert_kpis`).

**Repo facts (verified):**
- `backend/extraction/kpi_extractor.py` currently: `KPI` dataclass (`metric_name, value: float, unit, period, confidence` + `to_dict()`), `KPIRecord(BaseModel)` (`metric_name, value: float, unit, period, confidence`), `KPIPayload(BaseModel)` (`kpis: list[KPIRecord]`, `citations: list[str]`), `KPIExtractor(llm).extract(text, ticker)` via `llm.generate_structured(prompt, schema=KPIPayload, system=_SYSTEM)`. All LLM work already runs on `OllamaLLMClient`.
- **Consumer to stay compatible with:** `backend/api/routes/documents.py` builds `KPIModel(metric_name=k.metric_name, value=k.value, unit=k.unit, period=k.period, confidence=k.confidence)` and passes `[k.to_dict()]` to `db.insert_kpis`. `KPIModel.value` is `float` (required) in `api/schemas.py`.
- `PineconeStore.similarity_search(text, top_k, ticker, fiscal_year, ...)` exists (Phase 6) — note the **live index is document-schema**, so Pinecone mode will raise `PineconeConfigError` until it's recreated; markdown mode must be fully independent of Pinecone.
- `data/markdown/` holds `APPLE_2024.md`, `MICROSOFT_2024.md`, `TESLA_2024.md`; `chunking.semantic_chunker.parse_entity_metadata` maps them to ticker/fiscal_year (`MICROSOFT_2024` → MSFT/2024); `Chunk` has `chunk_id, company, ticker, fiscal_year, section, page_number, text, chunk_index` + `as_record()`.
- `data/extracted_kpis/` does not exist yet. `OllamaLLMClient.generate_structured` validates against a Pydantic `BaseModel` and strips thinking blocks; `OLLAMA_DISABLE_THINKING=true` is the default.
- Guardrail: `extraction/` is a leaf layer (`extraction → database`); importing `vectorstore` is a **documented deviation for this phase** (same pattern as `ingestion/ingest_pinecone.py` in Phase 6) — Pinecone imports must be **lazy (inside the function)** to keep the module import-safe without Pinecone installed. Note it in the commit message.
- Tests: pytest with dependency-injected fakes (see `tests/test_pinecone_store.py` fakes), `tests/conftest.py` already makes `backend/` importable; live tests `skipif`-gated on Ollama reachability.

## Decisions (no clarifying questions needed)
- **Canonical numeric scale:** currency KPIs normalize to **raw USD** (`millions` → ×1e6, `billions` → ×1e9, `thousands` → ×1e3); `Operating Margin` in **percent** (0–100). Keep the original display (`value_display`, e.g. `"$94.9B"`) and the reported scale alongside.
- **`KPI.value` becomes `float | None`** (missing metric → `None` + `confidence 0.0`); one-line compat filter in `documents.py` so the API response model (`KPIModel.value: float`) never receives `None`.
- **Derived metrics:** FCF = Operating Cash Flow − CapEx; Operating Margin = Operating Income / Revenue × 100 (only when the filing doesn't report them directly). `derived=True` + methodology note; confidence = min(component confidences).
- **Auxiliary metrics** (`capital_expenditures`, `operating_income`) are requested at the payload level for derivation, not part of the 6 KPIs.
- Output contract: `data/extracted_kpis/{TICKER}_{FISCAL_YEAR}_kpis.json` (gitignored like `data/markdown/`, dir kept with `.gitkeep`), JSON also available on stdout via `--json`.

## File changes

### 1. `backend/extraction/kpi_extractor.py` (EXTEND — preserve existing names/behavior)
- **New `Citation` dataclass:** `section: str|None, page_number: int|None, source_file: str|None, chunk_id: str|None, quote: str|None`; `to_dict()`.
- **Extend `KPIRecord`** (backward-compatible, all new fields optional/defaulted): `value: float | None`, `value_display: str|None`, `scale: str|None` (`millions|billions|thousands|percent|unspecified`), `confidence: float|None`, `citations: list[CitationModel]` (Pydantic mirror of `Citation`). Keep `KPIPayload.kpis` + `KPIPayload.citations`; add `auxiliary: AuxiliaryMetrics` (pydantic: `capital_expenditures: KPIRecord|None`, `operating_income: KPIRecord|None`) and `methodology: dict[str,str]` (defaults empty).
- **Extend `KPI` dataclass** (existing fields unchanged, new ones defaulted): `value: float | None`, `ticker: str|None`, `fiscal_year: int|None`, `currency: str = "USD"`, `derived: bool = False`, `value_display: str|None`, `scale: str|None`, `citations: list[Citation] = []`. `to_dict()` adds `source_page` (first citation's page — matches Phase 8 DB column), `derived`, `currency`, `ticker`, `fiscal_year`, `value_display`, `scale`, `citations`; existing keys kept.
- **Pure normalization helpers** (unit-testable, no I/O):
  - `parse_displayed_value(display: str|None) -> tuple[float|None, str|None]` — regex-parse `$1,234M` / `1.2B` / `37.5%` / `(500)` (parentheses = negative), returning raw number + detected scale.
  - `to_canonical(value: float|None, scale: str|None, metric_kind: str) -> float|None` — apply scale factor for `USD` metrics; percent stays as-is (0–100).
  - `clamp_confidence(v) -> float` — clamp to [0,1]; missing → 0.0.
  - `derive_fcf(ocf, capex, ...) -> KPI|None` and `derive_operating_margin(op_income, revenue, ...) -> KPI|None` — `derived=True`, `value_display` formula note, `methodology` text, confidence = min of inputs.
- **Prompt (6 KPIs):** `_build_prompt` rewritten to request exactly: `Revenue, Net Income, Operating Cash Flow, Free Cash Flow, Total Debt, Operating Margin` plus auxiliary `capital_expenditures` + `operating_income`, each with `value_display`, `scale`, `confidence`, and citations (`section`, `page_number`, `chunk_id` when given). Instruct: report what the filing says; omit (null) what it doesn't; never invent numbers.
- **Extend `KPIExtractor`:**
  - `extract(text, ticker=None, fiscal_year=None, chunks=None)` — direct mode: same LLM call, then post-process: canonical values, derived FCF/margin, missing → `value=None, confidence=0.0`, clamp confidence, attach citations (chunk section/page/chunk_id when `chunks` provided). Returns `list[KPI]` (all 6, including missing-as-None when `fiscal_year` given — the "full record" mode; without `fiscal_year` keep current found-only behavior for the API path).
  - NEW `extract_for_filing(ticker, fiscal_year, source="markdown"|"pinecone", store=None, chunker=None, llm=None, top_k=6)` → `KPIExtractionResult` (dataclass: `ticker, fiscal_year, currency, period="FY{year}", source, generated_at, kpis: list[KPI], auxiliary: dict, methodology: dict, error: str|None`; `to_dict()` = the Phase-8-ready JSON contract).
    - `markdown`: locate `data/markdown/{NAME}_{YEAR}.md` (+ `_10K` variant) via filename scan + `parse_entity_metadata`, chunk with `SemanticChunker().chunk_file` (or reuse text directly), extract.
    - `pinecone` (documented guardrail deviation; **lazy import** of `PineconeStore`): 3 targeted `similarity_search` queries (constants in module): operations ("consolidated statements of operations total revenue net income operating income"), balance sheet ("total debt short-term borrowings long-term debt notes payable"), cash flows ("cash flows from operating activities capital expenditures purchases of property and equipment"), each `top_k=6` filtered by `ticker`/`fiscal_year`; dedupe by `chunk_id`, order by score, concatenate chunk texts (with `[i] section/page` headers) as the extraction context; citations from `RetrievedChunk.metadata`.
- Keep `_SYSTEM`, `KPIPayload`, `KPIRecord`, `KPIExtractor.__init__(llm=None)` signatures intact.

### 2. `backend/extraction/run_kpi_extraction.py` (NEW — orchestrator + CLI)
- `discover_targets(input_dir=Path("data/markdown"), tickers=None, fiscal_year=None) -> list[(ticker, fiscal_year)]` — from `parse_entity_metadata` over `*.md` (same convention as `ingest_pinecone`); when no tickers given, restrict to spec targets `TSLA/AAPL/MSFT` when present.
- `run_extraction(tickers, fiscal_year, source="markdown", dry_run=False, out_dir=Path("data/extracted_kpis")) -> ExtractionSummary`: per-target `KPIExtractor(...).extract_for_filing(...)`; `dry_run=True` resolves targets + (markdown mode) chunks, logs counts, makes **no LLM calls and writes nothing**; failures isolated per target (`failed: [{ticker, fiscal_year, error}]`), matching `ingest_pinecone`'s `IngestSummary` pattern.
- Output: one JSON file per target `{out_dir}/{TICKER}_{YEAR}_kpis.json` (content = `KPIExtractionResult.to_dict()`); `--json` prints the combined list to stdout instead; `--limit N` optional.
- `main()` CLI: `--ticker` (repeatable), `--fiscal-year`, `--source [pinecone|markdown]` (default `markdown`), `--dry-run`, `--json`, `--out-dir`, `--limit`; JSON summary to stdout (same style as `ingest_pinecone`/`semantic_chunker` CLIs).

### 3. `data/extracted_kpis/.gitkeep` (NEW) + `.gitignore`
- Add `data/extracted_kpis/*` (keep `.gitkeep`), mirroring the `data/markdown/` pattern; generated JSON never committed.

### 4. `backend/api/routes/documents.py` (MINIMAL compat edit)
- Filter `value is None` KPIs before building `KPIModel` (and before `db.insert_kpis`) so the Phase-10 API contract (`KPIModel.value: float`) stays valid. No other API changes.

### 5. `tests/test_kpi_extractor.py` (NEW)
- Fakes: `FakeLLM` (scripted `generate_structured`/`extract_json` returning `KPIPayload` from canned JSON — covers all 6 KPIs + auxiliaries), `FakeStore` (records `similarity_search` calls, returns canned `RetrievedChunk`s with metadata), sample 10-K excerpt constants (Statements of Operations / Balance Sheet / Cash Flows with realistic tables, `in millions`, parenthesized negatives, one figure `in billions`).
- Cases:
  - All 6 KPIs extracted with citations (section/page/chunk) preserved from markdown chunks.
  - Scale normalization: `94,930` millions → 94_930_000_000; `2.7B` → 2_700_000_000; `37.5%` → 37.5 (unit `percent`); `(1,234)` → negative.
  - Derived FCF (OCF − CapEx) marked `derived=True` + methodology note; derived Operating Margin when not stated; non-derived when filing reports it.
  - Missing metric → `value=None, confidence=0.0`, no hallucinated numbers (FakeLLM omits the metric).
  - Confidence clamping (LLM returns 1.5 → 1.0).
  - Pinecone mode: 3 targeted queries issued with `ticker`/`fiscal_year` filters, dedupe by `chunk_id`, citations from metadata; `store` failure → `KPIExtractionResult.error` (no crash).
  - `extract_for_filing` markdown mode on `tmp_path` sample file (uses `parse_entity_metadata` naming `MSFT_2024.md`).
  - `KPI.to_dict()` contains all Phase-8 keys (`metric_name, value, unit, period, source_page, confidence`, plus new ones) and is accepted shape by `AzureSQL.insert_kpis` param mapping (assert key presence, no DB call).
  - CLI/orchestrator: `run_extraction` dry-run writes nothing (no files, no LLM calls); real run (fakes) writes one JSON per target with the full contract; `--json`/stdout path via `main()` with monkeypatched argv (pattern from `test_ingest_pinecone`).
- Live smoke (gated, `skipif` like `test_ollama_llm.py._ollama_reachable`): real `OllamaLLMClient` + markdown mode on a small realistic 10-K excerpt (no Pinecone, no files written) → assert ≥4 of 6 KPIs non-None, `value_display` present, confidence in [0,1].

### 6. Docs (minimal)
- `README.md` layout: `data/` line gains `extracted_kpis/` (gitignored, `.gitkeep`); Phase 7 row already correct ("local Ollama").
- `AGENTS.md`: no change needed (Phase 7 already "KPI extraction (local Ollama)").
- No PRD changes; **do not implement Phase 8** (no DB writes, no `azure_sql` changes).

## Out of scope
- Phase 8 Azure SQL ingestion (JSON files are the hand-off; `to_dict()` already aligns with `insert_kpis` columns).
- Pinecone document-schema fix (Phase 6 finding) — Pinecone mode degrades to a recorded error until the index is recreated; markdown mode is the default.
- Multi-year / quarterly KPIs, non-USD currencies, and ticker lists beyond what's discovered.

## Execution order
1. Extend `kpi_extractor.py` (types + normalization + prompt + two modes).
2. `run_kpi_extraction.py` orchestrator/CLI + `data/extracted_kpis/.gitkeep` + `.gitignore`.
3. `documents.py` one-line None-filter.
4. Tests.
5. Verify.

## Verification
- `python -m compileall backend tests` clean.
- `.venv/bin/python -m pytest tests -q` all green (live smoke runs — Ollama is up; Pinecone live stays skipped, no new dependency on it).
- CLI demo on real data: `cd backend && ../.venv/bin/python -m extraction.run_kpi_extraction --ticker MSFT --fiscal-year 2024 --dry-run` → targets resolved, 0 LLM calls, clean summary; then a real run (markdown source) writes `data/extracted_kpis/MSFT_2024_kpis.json` (show a snippet in the report).
- `grep -ri "azure_openai\|AZURE_OPENAI" backend/ tests/` → zero hits (regression).
- `git status`: no `.env` touched, no generated JSON staged (gitignored).

## Risks / notes
- `qwen3.5:4b` is small: extraction accuracy on dense tables is imperfect — mitigations: section-targeted context (not whole filing), explicit "omit rather than invent" instruction, confidence gating, derived-metric cross-checks. Live smoke asserts structure + a few known values, not perfection.
- LLM JSON may miss `scale` when the filing states "in millions" once for a table — prompt says to use the table's stated units; missing scale → `unspecified` + value kept as displayed number (no silent ×1e6).
- `KPI.value` Optional-ness: only `documents.py` consumes `KPI` today; the filter edit keeps it sound. `insert_kpis` (Phase 8) will receive `None`-free rows from the filtered route; standalone JSON files may contain `value: null` by design.
