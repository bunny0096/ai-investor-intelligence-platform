# Architecture Guardrails

Hard constraints for AI agents and developers working on this repository.
These are non-negotiable unless a phase explicitly documents a deviation.

## Boundaries

- **Layering.** Pipeline modules stay decoupled: `ingestion → chunking →
  vectorstore` and `extraction → database`. Only `rag/` and `api/` may call
  multiple layers; leaf modules must not import upward or across layers.
- **No new frameworks.** Do not add a new framework or major dependency
  outside the approved stack (Python 3.12, FastAPI, LangChain, Ollama,
  Pinecone, Azure SQL, SQLAlchemy, React + Vite + TypeScript,
  Docker Compose). Justify any exception in the PR/commit message.
- **LLM brain = local Ollama only.** All LLM chat, KPI extraction, and RAG
  synthesis must run against the local Ollama server (`http://localhost:11434`
  / `http://localhost:11434/v1`) using `qwen3.5:4b` (embeddings:
  `nomic-embed-text`). Microsoft Azure is database-only: `AZURE_SQL_*` stays
  for Azure SQL persistence; any Azure OpenAI LLM usage (`AzureOpenAI`,
  `AzureChatOpenAI`, `azure_openai.py`, `AZURE_OPENAI_*`) is prohibited.
- **Secrets.** Never hardcode keys, connection strings, or credentials in
  code or files. Read all configuration from the environment; `.env` is
  gitignored and `.env.example` is the only committed template.
- **Data isolation.** `data/raw_pdfs/` and `data/markdown/` are gitignored.
  Never commit filings, generated Markdown, or embeddings. Keep directories
  alive with `.gitkeep` only.
- **One phase = one commit.** Do not bundle unrelated work. Use Conventional
  Commits scoped by phase (see `AGENTS.md`).

## Backend conventions

- Keep modules small and import-safe: no side effects at import time, no
  global singletons that open connections; create clients in functions and
  close them after use.
- All I/O (Pinecone, Azure, Ollama, SQL) must be behind a thin wrapper in its
  dedicated module so the rest of the pipeline can be tested with fakes.
- FastAPI routers live in `backend/api/routes/`; Pydantic models in
  `backend/api/schemas.py`. Routers must not build SQL or hit external
  services directly — call the pipeline modules.
- Prefer type hints and dataclasses/Pydantic over ad-hoc dicts across
  module boundaries.

## Frontend conventions

- The frontend talks to the API only through `frontend/src/services/api.ts`.
  Pages (`frontend/src/pages/*`) must not use `fetch`/`axios` directly.
- Keep components in React + TypeScript; do not add a UI framework without
  justification.

## Verification

- Run `docker compose up` (or the relevant service) and exercise the affected
  endpoint/page before committing a phase.
- `git status` must be clean and `git diff` must contain no secrets before
  pushing.
