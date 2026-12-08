# AI-Powered Investor Intelligence Platform

End-to-end Financial Document Intelligence Platform using **Ollama (local LLM
+ embeddings), Pinecone, Azure SQL, FastAPI, React, and Docker Compose.**

Ingest SEC 10-K filings (PDF), convert to Markdown, semantically chunk, embed
locally with Ollama, store vectors in Pinecone, extract KPIs with the local
Ollama model (`qwen3.5:4b`), persist results to Azure SQL, expose a FastAPI
REST API, and visualize in a React frontend. The whole local stack runs with
Docker Compose.

## Architecture

```
PDF 10-K  ──►  Ingestion (PDF→Markdown)  ──►  Semantic chunking
                                                    │
                                                    ▼
                       Ollama embeddings  ──►  Pinecone vector store
                                                    │
        Local Ollama LLM KPI extraction ◄── retrieved chunks
                 │
                 ▼
             Azure SQL (KPIs, documents, companies)
                 │
                 ▼
             FastAPI REST API  ◄──►  React frontend (Dashboard / Compare / Research)
```

## Project layout

```
backend/            Python pipeline + FastAPI service
  ingestion/        PDF → Markdown + Pinecone ingestion (ingest_pinecone.py)
  chunking/         semantic chunker
  llm/              Local Ollama LLM client
  vectorstore/      Pinecone store + Ollama embedder
  extraction/       KPI extractor (kpi_extractor.py + run_kpi_extraction.py)
  database/         Azure SQL (schema.sql + azure_sql.py)
  rag/              RAG pipeline
  api/              FastAPI app + REST routes
frontend/           React + TypeScript UI (nginx-served)
data/               raw_pdfs/, markdown/ and extracted_kpis/ (gitignored, .gitkeep tracked)
docs/PRD.md         product requirements & phase plan
.kilo/rules/        architecture guardrails for AI agents
```

## Phases

| Phase | Scope |
|------:|-------|
| 1 | Scaffolding & configuration |
| 2 | PDF ingestion (PDF → Markdown) |
| 3 | Ingestion pipeline & storage |
| 4 | Semantic chunking |
| 5 | Ollama embeddings |
| 6 | Pinecone vector store |
| 7 | KPI extraction (local Ollama `qwen3.5:4b`) |
| 8 | Azure SQL persistence |
| 9 | RAG pipeline |
| 10 | FastAPI REST API |
| 11 | React frontend |
| 12 | Docker Compose orchestration |

Phase 13 (AKS deployment) is intentionally out of scope. See `docs/PRD.md`.

## Getting started

1. Install [Docker](https://docs.docker.com/get-docker/) and Docker Compose.
2. `cp .env.example .env` and fill in Pinecone / Azure SQL values. Ollama
   (embeddings + LLM) runs locally and defaults to `http://localhost:11434`.
3. Pull the models into Ollama:
   `ollama pull nomic-embed-text` and `ollama pull qwen3.5:4b`.
4. `docker compose up --build`
5. Backend API at `http://localhost:8000` (docs at `/docs`), frontend at
   `http://localhost:3000`.

## Commit workflow

This project is developed as one Conventional Commit per phase. Run
`/commit-phase` to stage a completed phase, write the commit message, and push
to `origin main`. See `AGENTS.md` for agent rules.
