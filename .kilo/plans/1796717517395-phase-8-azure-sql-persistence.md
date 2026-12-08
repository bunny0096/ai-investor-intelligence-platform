# Phase 8: Azure SQL Database Persistence Plan

## Context

The repository has partial Azure SQL implementation in `backend/database/azure_sql.py` and `backend/database/schema.sql`. Phase 7 KPI extraction produces JSON files in `data/extracted_kpis/`. Phase 8 needs to:

1. Extend schema to match Phase 7 KPI fields with proper unique constraint for idempotent upserts
2. Add robust connection handling with env validation and ODBC driver guidance
3. Implement idempotent `upsert_kpis` with `MERGE` or `UPDATE` + `INSERT`
4. Add CLI to ingest Phase 7 JSON files into Azure SQL
5. Add comprehensive unit tests and gated live smoke test

## Key Findings

### Existing Code

- `backend/database/azure_sql.py`: `AzureSQL` class with connection, `ensure_schema()`, `upsert_company()`, `upsert_document()`, `insert_kpis()`, `list_documents()`, `summary_counts()`, `get_kpis()`
- `backend/database/schema.sql`: `companies`, `documents`, `kpis` tables with constraints
- `backend/api/routes/documents.py`: Calls `db.insert_kpis()` with `[k.to_dict() for k in kpis]`
- `backend/extraction/kpi_extractor.py`: `KPI` dataclass with `to_dict()` including all Phase 7 fields
- `backend/extraction/run_kpi_extraction.py`: Writes JSON to `data/extracted_kpis/{ticker}_{fy}_kpis.json`

### Gaps

1. **Schema mismatch**: Current `kpis` table lacks `currency`, `derived`, `value_display`, `scale`, `citations_json`, `updated_at` columns
2. **Unique constraint**: Current is `(document_id, metric_name, period)` but requirement is `(ticker, fiscal_year, metric_name)` for idempotent upserts
3. **Value handling**: Current `value FLOAT NOT NULL` but Phase 7 KPIs can have `value=None` (need nullable column)
4. **Connection validation**: Missing env validation and ODBC driver guidance on macOS
5. **Idempotent upsert**: `insert_kpis` uses `INSERT` only, not `MERGE` or `UPDATE` + `INSERT`
6. **CLI**: No `ingest_kpis_sql.py` or CLI entrypoint
7. **Tests**: No `tests/test_azure_sql.py`

## Decisions

### 1. Schema Changes
- Add columns: `currency` (VARCHAR(8) DEFAULT 'USD'), `derived` (BIT DEFAULT 0), `value_display` (NVARCHAR(64)), `scale` (VARCHAR(32)), `citations_json` (NVARCHAR(MAX)), `updated_at` (DATETIME2 DEFAULT SYSUTCDATETIME())
- Change `value` to `FLOAT NULL`
- Change unique constraint from `(document_id, metric_name, period)` to `(ticker, fiscal_year, metric_name)`
- Make `document_id` and `company_id` nullable on `kpis` (NULLable) to allow Phase 7 JSON ingestion without requiring prior document ingestion
- Keep `document_id`, `company_id` FKs for referential integrity (nullable FKs)

### 2. Connection & Env Validation
- Use `python-dotenv` to load `.env` from repo root
- Validate `AZURE_SQL_SERVER`, `AZURE_SQL_DATABASE`, `AZURE_SQL_USERNAME`, `AZURE_SQL_PASSWORD`
- Build connection URL using `sqlalchemy.engine.URL.create()` (or `urllib.parse.quote_plus`) to safely encode password (handles `@`, `?`, etc.)
- Provide macOS ODBC driver guidance in error messages
- Never log credentials in errors

### 3. Idempotent Upsert
- Use `MERGE` statement for atomic upsert on `(ticker, fiscal_year, metric_name)`
- Terminate T-SQL `MERGE` statement with trailing semicolon (`;`)
- Serialize `citations` via `json.dumps(...)` into `citations_json`
- Handle `value=None` gracefully (store as NULL)

### 4. CLI
- New file: `backend/database/ingest_kpis_sql.py`
- Read `data/extracted_kpis/*_kpis.json`
- Flags: `--ticker`, `--fiscal-year`, `--input-dir`, `--init-schema`, `--dry-run`
- `--dry-run` validates JSON and prints upsert plan without DB connection
- Output JSON summary: `{files, rows_upserted, skipped, failed}`

### 5. Tests
- `tests/test_azure_sql.py` with mocked `pyodbc`/`sqlalchemy`
- Gated live smoke test (runs only when env vars set and reachable)
- Verify zero `azure_openai` references

## Tasks

### A. Database Schema & Connection (backend/database/azure_sql.py)
1. Update `_connection_url()` to load `.env` from repo root with safe password encoding
2. Add env validation with clear error messages (include ODBC driver guidance)
3. Update `ensure_schema()` with idempotent `ALTER TABLE` migrations:
   - `IF OBJECT_ID('dbo.kpis', 'U') IS NOT NULL` → check columns with `COL_LENGTH` and `ALTER TABLE ... ADD` if missing
   - `ALTER TABLE dbo.kpis ALTER COLUMN value FLOAT NULL`
   - Ensure unique constraint/index on `(ticker, fiscal_year, metric_name)` exists
4. Add `upsert_kpis()` with `MERGE` statement (terminate with `;`, serialize citations via `json.dumps`)
5. Update `insert_kpis()` to delegate to `upsert_kpis()` (maintain backward compatibility)
6. Add `get_kpis(ticker=None, fiscal_year=None)`, `compare_kpis(tickers, metric_name=None, fiscal_year=None)`, `list_filings()`
7. Handle `value=None` in KPI mapping
8. Make `document_id` and `company_id` nullable in upsert_kpis() for Phase 7 JSON ingestion

### B. Schema Migration (backend/database/schema.sql)
1. Add new columns to `kpis` table: `currency`, `derived`, `value_display`, `scale`, `citations_json`, `updated_at`
2. Change `value` to `FLOAT NULL`
3. Make `document_id` and `company_id` nullable on `kpis` (allow NULL)
4. Change unique constraint to `(ticker, fiscal_year, metric_name)`

### C. CLI Ingestion (backend/database/ingest_kpis_sql.py)
1. Parse JSON files from `data/extracted_kpis/`
2. Resolve `ticker` and `fiscal_year` from top-level JSON or each KPI dict (parse `FY2024` from `period` if missing)
3. Auto-upsert `companies` and `documents` records inside CLI before calling `upsert_kpis()` (or rely on nullable FKs)
4. Implement `--dry-run` mode (validate JSON, print upsert plan without DB connection)
5. Implement real ingestion with `AzureSQL.upsert_kpis()`
6. Print JSON summary: `{files, rows_upserted, skipped, failed}`
7. Flags: `--ticker`, `--fiscal-year`, `--input-dir`, `--init-schema`, `--dry-run`

### D. Tests (tests/test_azure_sql.py)
1. Unit tests with mocked connections
2. Gated live smoke test
3. Verify no `azure_openai` references

## Implementation Order

1. Update `schema.sql` (nullable FKs, new columns, unique constraint)
2. Update `azure_sql.py` (connection URL encoding, env validation, idempotent `ensure_schema()` with `ALTER TABLE`, `upsert_kpis()` with `MERGE` + `json.dumps`, nullable FK handling)
3. Create `ingest_kpis_sql.py` (JSON parsing, ticker/fiscal_year resolution, auto-upsert companies/documents, dry-run mode)
4. Create `tests/test_azure_sql.py` (unit tests with mocked connections, gated live smoke test, verify no azure_openai references)
5. Run tests and verify

## Files to Modify/Create

- `backend/database/schema.sql`
- `backend/database/azure_sql.py`
- `backend/database/ingest_kpis_sql.py`
- `tests/test_azure_sql.py`

## Compliance

- [x] No Azure OpenAI code (only Azure SQL)
- [x] Local Ollama only for LLM/embeddings
- [x] One phase = one commit
- [x] No secrets in repo
- [x] Preserve existing public contracts
- [x] Follow architecture guardrails