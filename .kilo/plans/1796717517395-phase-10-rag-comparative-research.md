# Phase 10: RAG & Comparative Research Plan

## Context

Phase 9 implemented the FastAPI backend with dependency injection and core endpoints. Phase 10 enhances the RAG research pipeline and comparative analysis endpoint to deliver grounded, cited insights and multi-ticker comparisons using:
- **RAG Pipeline**: Pinecone vector search → Ollama LLM synthesis with explicit citations
- **Comparative Analysis**: Azure SQL KPI lookups → Ollama LLM summary synthesis

## Key Requirements

1. **Grounded RAG Research**:
   - Retrieve context from Pinecone with `ticker`/`fiscal_year` filters
   - Format citations with `ticker`, `fiscal_year`, `section`, `page_number`, and `document`
   - Instruct LLM to ground answers in retrieved context (no fabrication)
   - Enrich with Azure SQL KPIs when available

2. **Comparative Analysis**:
   - Compare `TSLA`/`AAPL`/`MSFT` (or requested tickers) across metrics/years
   - Fetch KPIs from Azure SQL
   - Generate concise LLM-synthesized comparative summaries

3. **Testing**:
   - Mock dependencies (Azure SQL, Pinecone, Ollama)
   - Verify citation formatting and grounding
   - Test comparative summary logic and edge cases

## Implementation Tasks

### A. Enhance RAG Pipeline (`backend/rag/rag_pipeline.py`)
1. Modify `answer()` to accept `ticker`/`fiscal_year` filters for Pinecone search
2. Format retrieved chunks with explicit source metadata in citations
3. Instruct LLM to:
   - Strictly ground answers in retrieved context
   - State when evidence is missing
   - Include KPI data from Azure SQL where available (optional, with graceful degradation)
4. Return structured `CitedChunk` list with source details
5. Accept injected dependencies (`store`, `embedder`, `llm`, optional `db`) for testability

### B. Update Research Endpoint (`backend/api/routes/research.py`)
1. Pass `ticker`/`fiscal_year` from request to RAGPipeline
2. Validate and handle empty search results gracefully
3. Inject dependencies (`get_rag_pipeline`, `get_db`) via `Depends` from `api.deps`
4. Return formatted `ResearchResponse` with grounded answer and citations

### C. Enhance Comparative Analysis (`backend/api/routes/compare.py`)
1. Fetch KPIs from Azure SQL for requested tickers/metrics/years
2. Generate LLM-synthesized comparative summary using KPI data (with graceful fallback on failure)
3. Return `CompareResponse` with raw KPI rows + synthesized summary (empty string if summary fails)
4. Ensure GET and POST handlers share the same KPI lookup and summary logic

### D. Update API Schemas (`backend/api/schemas.py`)
1. Add `summary: str = ""` (default empty string) to `CompareResponse` for backward compatibility
2. Ensure `CitedChunk` includes all required source fields

### E. Tests (`tests/test_rag_compare.py`)
1. Mock Azure SQL, Pinecone, and Ollama dependencies
2. Test RAG citation formatting and grounding edge cases
3. Test comparative summary generation with/without KPI data
4. Verify service unavailability handling (e.g., Pinecone down)

## Validation

1. Run `python -m compileall backend tests`
2. Execute `pytest` with new/updated tests
3. Verify zero `azure_openai` references in codebase
4. Manual testing:
   - RAG query with/without ticker/fiscal_year filters
   - Comparative analysis for TSLA/AAPL/MSFT across metrics
   - Edge cases (missing KPIs, empty search results)

## Files to Modify/Create

- `backend/rag/rag_pipeline.py`
- `backend/api/routes/research.py`
- `backend/api/routes/compare.py`
- `backend/api/schemas.py`
- `tests/test_rag_compare.py`

## Compliance

- [x] Local Ollama only (no Azure OpenAI)
- [x] Pinecone vector store only
- [x] Azure SQL for structured data
- [x] No frontend/AKS deployment
- [x] Preserves existing public contracts