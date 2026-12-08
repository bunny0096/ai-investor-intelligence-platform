# Phase 9: FastAPI Backend API & Wiring Plan

## Context

Phase 8 completed Azure SQL persistence with `AzureSQL` class and `ingest_kpis_sql.py`. Phase 9 needs to wire FastAPI application with proper dependency injection, error handling, and API endpoints that use:
- Azure SQL for structured persistence (already implemented)
- Ollama LLM (`qwen3.5:4b`) for text generation (already implemented)
- Ollama Embedder (`nomic-embed-text`) for text embeddings (already implemented)
- Pinecone Vector Store (`investor-intelligence` index) for semantic search (already implemented)

The existing FastAPI API has basic structure but needs significant improvements in:
- Proper dependency injection for testability
- Comprehensive error handling and validation
- Missing endpoints (companies list, kpis list, compare, research)
- Health checks with proper service status
- Clean request/response validation

## Key Findings

### Existing Components

**FastAPI App** (`backend/api/main.py`):
- Basic FastAPI instance with CORS middleware
- Simple `/health` endpoint reporting Ollama, Pinecone, Azure SQL status
- Already includes routers from documents, dashboard, compare, research

**API Schemas** (`backend/api/schemas.py`):
- `KPI`, `Company`, `Document`, `IngestRequest/IngestResponse`
- `ResearchQuery`, `ResearchResponse` with `CitedChunk`
- `CompareRequest`, `CompareResponse` with `ComparisonRow`
- `DashboardSummary`, `HealthResponse`

**Existing Routes**:
- `documents.py`: `/` (list documents), `/ingest` (ingest PDF)
- `dashboard.py`: `/summary` (aggregate counts)
- `compare.py`: `POST /` (compare KPIs across tickers) - incomplete
- `research.py`: `POST /` (RAG research queries) - incomplete

**Data Layer**: `AzureSQL` with `summary_counts()`, `get_kpis()`, `upsert_kpis()`, `insert_kpis()`, `list_documents()`, `list_filings()` (Phase 8 implemented)

**Vector Store**: `PineconeStore()` with similarity search

**LLM**: `OllamaLLMClient()` with `qwen3.5:4b` model

**Embedder**: `OllamaEmbedder()` with `nomic-embed-text`

**RAG Pipeline**: `RAGPipeline()` - already exists but may need enhancement

### Gaps & Issues

1. **Dependency Injection**: Current API has hard-coded client creation, making unit testing difficult and creating circular import risks
2. **Health Endpoint**: `/health` doesn't actually test connections to services and can hang
3. **Missing Endpoints**: Companies list endpoint missing, missing `/api/kpis` endpoint
4. **Route Incomplete**: `compare.py` only supports POST, `research.py` incomplete, `documents.py` needs alignment with current interfaces
5. **Error Handling**: Basic error handling needed
6. **Service Validation**: Need to check actual service connectivity in health checks with timeouts
7. **Configuration**: Need proper `.env` loading and validation
8. **KPI Filtering**: `documents.py` needs to filter `value is None` before constructing `KPIModel`

## Decisions

### 1. API Structure
- Keep existing FastAPI app structure
- Create dedicated dependency module (`backend/api/deps.py`) for all lazy dependency providers
- Refactor all routers to use dependency injection from `api.deps`
- Implement missing endpoints
- Add comprehensive error handling

### 2. Health Checks
- `/api/health` should test actual service connectivity with ~2s timeouts per dependency
- Graceful degradation when services are unavailable (return status "degraded" not "error")
- Detailed status for each service component without leaking secrets
- Fast non-blocking behavior even when dependencies are paused/offline

### 3. Dependency Injection
- Create dedicated dependency module `backend/api/deps.py` with `get_db()`, `get_pinecone_store()`, `get_llm_client()`, `get_embedder()` functions
- All routes import dependency providers from `api.deps` to avoid circular imports
- Allow override in tests via `app.dependency_overrides`
- Use lazy initialization to avoid import-time errors

### 4. Endpoint Implementation
- `GET /api/companies`: List companies from Azure SQL
- `GET /api/kpis`: Get KPIs with query filters
- `GET /api/compare`: Comparison endpoint (tickers, fiscal_year, metric_name via query params)
- `POST /api/compare`: Comparison endpoint (CompareRequest body)
- `POST /api/research`: RAG endpoint (use existing research.py logic)
- Enhance `/api/health`: Add actual connectivity checks with ~2s timeouts

### 5. Error Handling
- Use HTTPException with structured error responses
- Add validation for request payloads
- Graceful error messages without leaking sensitive information

### 6. Configuration
- Load `.env` from repository root
- Validate required environment variables
- Provide clear error messages for missing configuration

## Tasks

### A. Create Dependency Injection Module (`backend/api/deps.py`)
1. Create `get_db()`, `get_pinecone_store()`, `get_llm_client()`, `get_embedder()` functions
2. Use lazy initialization to avoid import-time errors
3. Provide dependency factory pattern for test overrides
4. Include timeout configuration for health checks

### B. Update API Schemas (`backend/api/schemas.py`)
1. Add validation for required fields
2. Add service status models for health checks
3. Improve error response models

### C. Implement Missing Endpoints
1. `companies.py` router: `GET /companies`
2. `kpis.py` router: `GET /kpis` with filters
3. `documents.py` router: Enhanced with dependency injection and `value is None` filtering
4. Update `dashboard.py` to use proper dependency injection
5. Update `compare.py` to support both GET and POST with dependency injection
6. Update `research.py` to use proper dependency injection and error handling

### D. Update FastAPI App (`backend/api/main.py`)
1. Improve environment variable loading (from repo root)
2. Configure FastAPI app with proper error handling middleware
3. Implement fast non-blocking health checks with timeouts
4. Register all routers
5. Add graceful degradation for service unavailability

### E. Tests
1. Add comprehensive API tests in `tests/test_api.py`
2. Test dependency injection with mocks using `app.dependency_overrides`
3. Test error conditions and edge cases
4. Test service unavailability gracefully
5. Test health endpoint with timeouts

### F. Validation
1. Run `python -m compileall backend tests`
2. Run `pytest` tests
3. Verify no forbidden imports in code
4. Verify all endpoints work correctly

### B. Update API Schemas (`backend/api/schemas.py`)
1. Add validation for required fields
2. Add service status models
3. Improve error response models

### C. Implement Missing Endpoints
1. `companies.py` router: `GET /companies`
2. `kpis.py` router: `GET /kpis` with filters
3. Enhance `compare.py` with better implementation (support both GET and POST)
4. Enhance `research.py` with better implementation
5. Update `dashboard.py` to use proper dependency injection

### D. Fix Existing Routers
1. Update `compare.py` to handle periods and use dependency injection (support both GET and POST)
2. Update `research.py` to use proper dependency injection and error handling
3. Update `dashboard.py` to use dependency injection
4. Update `documents.py` to use dependency injection and filter `value is None` KPIs

### E. Tests
1. Add comprehensive API tests in `tests/test_api.py`
2. Test dependency injection with mocks
3. Test error conditions and edge cases
4. Test service unavailability gracefully

### F. Validation
1. Run `python -m compileall backend tests`
2. Run `pytest` tests
3. Verify no forbidden imports in code
4. Verify all endpoints work correctly

## Implementation Order

1. Create dependency injection module `backend/api/deps.py`
2. Update API schemas with better validation
3. Create missing router files (`companies.py`, `kpis.py`)
4. Enhance existing routers with dependency injection from `api.deps`
5. Update FastAPI app (`backend/api/main.py`) with fast health checks and dependency overrides
6. Write comprehensive API tests (`tests/test_api.py`)
7. Run full test suite and validation

## Files to Modify/Create

- `backend/api/deps.py` - Dedicated dependency injection module
- `backend/api/main.py` - Enhanced FastAPI app with fast health checks
- `backend/api/schemas.py` - Enhanced API schemas with better validation
- `backend/api/routes/companies.py` - New router for companies list
- `backend/api/routes/kpis.py` - New router for KPIs list
- `backend/api/routes/compare.py` - Enhanced compare endpoint (support both GET and POST)
- `backend/api/routes/research.py` - Enhanced research endpoint
- `backend/api/routes/documents.py` - Updated to use dependency injection and filter `value is None` KPIs
- `tests/test_api.py` - Comprehensive API tests

## Compliance

- [x] No Azure OpenAI code (only Azure SQL)
- [x] Local Ollama only for LLM/embeddings
- [x] Pinecone vector store only
- [x] Clean FastAPI wiring and dependency injection
- [x] Preserve existing public contracts
- [x] Follow architecture guardrails