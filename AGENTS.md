# AGENTS.md

Guidance for AI coding agents (Kilo, and others) working in this repository.

## Project

AI-Powered Investor Intelligence Platform. An end-to-end financial document
intelligence pipeline: ingest SEC/10-K filings (PDF), convert to Markdown,
semantically chunk, embed with Ollama, store vectors in Pinecone, extract
KPIs with local Ollama (`qwen3.5:4b`), persist to Azure SQL, serve through a
FastAPI API, and visualize in a React frontend. Orchestration is Docker Compose.

## Tech stack

- Backend: Python 3.12, FastAPI, LangChain, Ollama (local LLM + embeddings),
  Pinecone, Azure SQL (SQLAlchemy + pyodbc).
- Frontend: React + TypeScript + Vite, served via nginx.
- Infra: Docker Compose. Phase 13 (AKS) is intentionally out of scope.

## Phases (1–12)

1. Scaffolding & configuration
2. PDF ingestion (PDF → Markdown)
3. Ingestion pipeline & storage
4. Semantic chunking
5. Ollama embeddings
6. Pinecone vector store
7. KPI extraction (local Ollama)
8. Azure SQL persistence
9. RAG pipeline
10. FastAPI REST API
11. React frontend
12. Docker Compose orchestration

See `docs/PRD.md` for detail and `.kilo/rules/architecture-guardrails.md` for
hard constraints.

## Rules for agents

- One phase = one logical unit of work and one commit.
- Never commit secrets: no `.env`, API keys, or connection strings in the repo.
  Use `.env.example` as the template; read values from the environment.
- Never stage or push `data/raw_pdfs/*.pdf` or `data/markdown/*.md` (they are
  gitignored to keep large filings out of Git). Directory structure is kept
  with `.gitkeep`.
- Do not overwrite existing files under `data/` or `backend/ingestion/` unless
  required for compatibility.
- Follow the architecture guardrails; do not introduce new dependencies or
  frameworks without justification.

## Commit workflow

After completing a phase, run `/commit-phase`. It checks `git status`/`git
diff`, verifies secrets are ignored, stages only that phase's files, writes a
Conventional Commit (e.g. `feat(phase-4): implement semantic chunking with
ollama embeddings`), and pushes to `origin main`.

## Useful commands

- `git status` / `git diff` — review changes before committing.
- `docker compose up` — run the full local stack.
- `docker compose run --rm backend` — enter the backend service.
