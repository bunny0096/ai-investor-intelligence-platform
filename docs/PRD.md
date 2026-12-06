# Product Requirements Document — AI-Powered Investor Intelligence Platform

## 1. Overview

An end-to-end financial document intelligence platform that ingests SEC 10-K
filings, turns them into queryable knowledge, and surfaces comparable KPIs to
support investor research.

**Value proposition:** analysts load a batch of filings and immediately get
structured KPIs (revenue, margins, debt, headcount, etc.), a semantic search /
Q&A layer over the full text, and cross-company comparisons — without manual
copy-paste from PDFs.

## 2. Targets & scope

- **In scope (Phases 1–12):** local, Docker-Compose-runnable pipeline + API +
  web UI.
- **Out of scope:** Phase 13 (AKS / Kubernetes deployment).

## 3. Data flow

```
10-K PDF → Markdown → semantic chunks → Ollama embeddings → Pinecone
                │
                └──► Azure OpenAI KPI extraction → Azure SQL
                                         │
              RAG (retrieval + generation) ◄── Pinecone + Azure OpenAI
                                         │
              FastAPI REST API ◄────────┘  (dashboard / compare / research)
                                         │
                              React frontend (Dashboard, Comparison, Research)
```

## 4. Phases & acceptance criteria

### Phase 1 — Scaffolding & configuration
Repo layout, `.gitignore`, `.env.example`, agent rules, Kilo commands.
- [ ] Directory tree matches `AGENTS.md`.
- [ ] No secrets in Git; `.env` ignored; `.env.example` present.

### Phase 2 — PDF ingestion (PDF → Markdown)
- [ ] `backend/ingestion/pdf_to_markdown.py` converts a 10-K PDF to a
  clean Markdown file under `data/markdown/`.
- [ ] Handles multi-hundred-page filings and writes one `.md` per filing.

### Phase 3 — Ingestion pipeline & storage
- [ ] Batch entry point scans `data/raw_pdfs/`, converts all PDFs, and is
  idempotent (re-running skips already-converted files).

### Phase 4 — Semantic chunking
- [ ] `backend/chunking/semantic_chunker.py` produces topic-coherent chunks
  with stable IDs and metadata (company, document, section).

### Phase 5 — Ollama embeddings
- [ ] Embedding step calls Ollama (`OLLAMA_EMBEDDING_MODEL`), vectors match
  the embedding model dimension.

### Phase 6 — Pinecone vector store
- [ ] `backend/vectorstore/pinecone_store.py` upserts and queries an index
  with `PINECONE_API_KEY` / `PINECONE_INDEX`.

### Phase 7 — KPI extraction (Azure OpenAI)
- [ ] `backend/extraction/kpi_extractor.py` returns structured KPIs
  (JSON schema) per company, tolerant of missing fields.

### Phase 8 — Azure SQL persistence
- [ ] `backend/database/schema.sql` defines the schema;
  `backend/database/azure_sql.py` persists KPIs and document metadata.

### Phase 9 — RAG pipeline
- [ ] `backend/rag/rag_pipeline.py` answers natural-language research queries
  using Pinecone retrieval + Azure OpenAI, citing source chunks.

### Phase 10 — FastAPI REST API
- [ ] Routers under `backend/api/routes/`: documents, dashboard, compare,
  research. Pydantic schemas in `backend/api/schemas.py`. OpenAPI docs at
  `/docs`.

### Phase 11 — React frontend
- [ ] Pages `Dashboard`, `Comparison`, `Research` call the API through
  `frontend/src/services/api.ts`.

### Phase 12 — Docker Compose orchestration
- [ ] `docker compose up` brings up Ollama, backend, and frontend together;
  frontend proxies to the backend.

## 5. Non-functional requirements

- **Reproducibility:** pin dependencies; document required Ollama model.
- **Security:** secrets only via environment; no credentials in code.
- **Observability:** structured logs (`LOG_LEVEL`) and a `/health` endpoint.
- **Idempotency:** re-running ingestion must not duplicate rows/vectors.

## 6. Data model (Azure SQL)

- `companies(id, ticker, name, sector, updated_at)`
- `documents(id, company_id, ticker, filing_type, period, source_path, ingested_at)`
- `kpis(id, document_id, company_id, metric_name, value, unit, period, source_page, confidence, extracted_at)`

## 7. Definition of done (per phase)

1. Code implemented per the module above.
2. Verified against the acceptance criteria (locally via Docker Compose).
3. No secrets in the diff; `git status` clean.
4. One Conventional Commit pushed to `origin main` (via `/commit-phase`).
