# Phase 6 Plan — Pinecone Vector Store & Ingestion

## Context

Phase 6 wires the existing pipeline outputs (Phases 2–5: PDF → Markdown → semantic `Chunk`s with Ollama embeddings) into the Pinecone index `investor-intelligence` (768-dim, cosine), with idempotent re-ingestion and a clean query API for later RAG.

**Repo facts (verified):**
- `backend/vectorstore/pinecone_store.py` exists but is broken for current `Chunk`s: `upsert()` reads `chunk.id` (AttributeError — `Chunk` has `chunk_id`) and `_record_metadata` reads `chunk.metadata` (doesn't exist — `Chunk` exposes `as_record()`).
- `Chunk` (in `backend/chunking/semantic_chunker.py`) carries: `chunk_id` (deterministic SHA-256, 64 chars), `company`, `ticker`, `fiscal_year` (int), `section`, `page_number` (int), `text`, `chunk_index` (int). No `source_file` field.
- `data/markdown/` and `data/raw_pdfs/` are empty (`.gitkeep` only) — live checks must use synthetic in-memory chunks, and any sample file must be cleaned up.
- Callers to stay compatible with: `rag/rag_pipeline.py` (`PineconeStore()` default ctor; `store.query(vector, top_k=, filters={"ticker": ...})`; `RetrievedChunk.text/.score/.metadata`; `_source_label` reads `metadata["ticker"]`/`metadata["document"]`), and `api/routes/documents.py` (`PineconeStore().upsert(vectors, chunks, namespace=request.ticker)`).
- `.env.example` has `PINECONE_API_KEY`, `PINECONE_INDEX`, deprecated `PINECONE_ENVIRONMENT`; no `PINECONE_HOST` / `PINECONE_INDEX_NAME`.
- No `.env` exists in the repo (gitignored). Ollama (localhost:11434, `nomic-embed-text` 768-dim) is up locally; `PINECONE_API_KEY` availability unknown — live checks must be gated.
- Deps: `pinecone==7.3.0` pinned; `httpx`, `python-dotenv`, `langchain-ollama` already in `backend/requirements.txt`. Test style: pytest, fakes injected via constructor/monkeypatch, live tests `skipif`-gated on reachability (see `tests/test_ollama_llm.py`).
- Guardrails: embeddings = local Ollama only; no new frameworks/deps; leaf layers don't import upward — `ingestion/ingest_pinecone.py` (user-specified location) will import `chunking` + `vectorstore`, a documented deviation for this phase (note it in the commit message).

## File changes

### 1. `backend/vectorstore/ollama_embeddings.py` (NEW)
`OllamaEmbedder` — local-Ollama embedding with batching, retry/backoff, dimension check.
- Loads `.env` from repo root + `backend/` via `python-dotenv` (absolute paths, same pattern as `llm/ollama_llm.py`).
- Env config with defaults: `OLLAMA_BASE_URL` (`http://localhost:11434`), `OLLAMA_EMBEDDING_MODEL` (`nomic-embed-text`), `OLLAMA_EMBED_BATCH_SIZE` (32), `OLLAMA_EMBED_MAX_RETRIES` (3).
- Calls native `POST {OLLAMA_BASE_URL}/api/embed` via `httpx` (`{"model": ..., "input": [texts]}`) — true batching, one request per batch. (Native endpoint preferred over `langchain_ollama.OllamaEmbeddings` which embeds one doc per call; no new deps.)
- Retry: exponential backoff + jitter on `httpx.TransportError`, timeouts, and 5xx; **no retry on 4xx** (clear error). Same helpers style as `llm/ollama_llm.py` (`_is_retryable`, `_retry_delay`).
- `embed_batch(texts) -> list[list[float]]`: chunk into batches, log batch progress (`i/n`), validate every vector has `EXPECTED_DIMENSION = 768` — mismatch raises `OllamaEmbeddingError` with the model + actual dim (fail loudly). `embed_query(text) -> list[float]` (single-item batch).
- `check_model_available()`: `GET /api/tags`, raise `OllamaEmbeddingError` ("start Ollama / `ollama pull nomic-embed-text`") when stopped/model missing — same pattern as `llm.ollama_llm.validate_ollama`.
- Constructor: no network I/O; accepts `base_url`, `model`, `batch_size`, `max_retries`, `timeout` overrides (testability).

### 2. `backend/vectorstore/pinecone_store.py` (REWRITE in place)
Keep public names `PineconeStore`, `RetrievedChunk`; constructor stays callable with no args.

**Pinecone SDK v7.3.0 compatibility (mandatory):**
- Initialize the client WITHOUT `host`: `pc = Pinecone(api_key=api_key)` so `pc.describe_index(index_name)` hits the control plane cleanly.
- Pass `host` at index-handle creation: `pc.Index(name=index_name, host=host)` when `host` is provided, else `pc.Index(index_name)`.
- `index.upsert()` takes dict vectors `{"id": vid, "values": vec, "metadata": meta}` (or 3-tuples `(vid, vec, meta)`) — NOT 4-tuples; `namespace` is a top-level kwarg: `index.upsert(vectors=batch, namespace=namespace)`.

- Loads `.env` (repo root + `backend/`) via `python-dotenv`; config resolution:
  - `PINECONE_API_KEY` (required → `PineconeConfigError` with actionable message, no secret values echoed).
  - Index name: `index_name` arg → `PINECONE_INDEX` → `PINECONE_INDEX_NAME` → default `investor-intelligence`.
  - `PINECONE_HOST` (optional, passed to `pc.Index(name=..., host=host)`; NOT to the client). **Never read `PINECONE_ENVIRONMENT`** (deprecated; ignored).
- `PineconeStore(index_name=None, api_key=None, host=None, index=None, check_dimension=True)` — `index` param injects a pre-built Pinecone index handle for tests (keeps `Pinecone(...)` construction out of unit tests).
- `verify_index()` (lazy, once, called from `upsert`/`query`): `describe_index(index_name)` on the control-plane client (v7.3.0: `pc.describe_index(index_name)`; fall back to the handle's `describe_index_sync()` only if the client method is absent — tolerate failure with a warning); when the response exposes `dimension` and it differs from 768 → raise `PineconeConfigError` ("index X is N dims, expected 768 (nomic-embed-text). Recreate the index with `--dimension 768 --metric cosine`").
- `upsert(vectors, chunks, namespace=None, source_file=None) -> int` (back-compatible signature):
  - Record ID: `getattr(chunk, "chunk_id") or getattr(chunk, "id") or sha256(text)` — deterministic → re-running ingestion is idempotent (Pinecone upserts overwrite same IDs).
  - Metadata (Pinecone-safe: str/int/float/bool only; keys `[a-zA-Z0-9_]+`): `ticker`, `company`, `fiscal_year` (int), `section`, `page_number` (int), `chunk_index` (int), `text` (truncated to 30 000 chars with a warning — Pinecone metadata limit is 32 KB/vector), optional `source_file`, and `document` alias = `source_file` or chunk `section` (keeps rag `_source_label` working).
  - Batching: split into `PINECONE_UPSERT_BATCH_SIZE` (default 32); each batch call is `index.upsert(vectors=[{"id": vid, "values": vec, "metadata": meta}, ...], namespace=namespace)` (dict vectors + top-level `namespace` kwarg per SDK 7.3.0); log per-batch progress; return total count.
  - Length-mismatch between `vectors` and `chunks` → `ValueError`.
- `query(vector, top_k=5, namespace=None, filters=None) -> list[RetrievedChunk]` (unchanged contract): map `matches` → `RetrievedChunk(text=meta.get("text",""), score, metadata)`; pass `filter=filters` straight through (None when no filters — Pinecone treats it as no filter).
- NEW `similarity_search(text, top_k=5, ticker=None, fiscal_year=None, namespace=None, embedder=None) -> list[RetrievedChunk]`: builds the Pinecone `filter` dict adding ONLY non-`None` keys — `{"ticker": ticker}` when ticker is not None, `{"fiscal_year": fiscal_year}` when fiscal_year is not None; when neither is active pass `filter=None` (never `{}`); embeds the query via injected/default `OllamaEmbedder`, delegates to `query`.
- NEW `delete(ids, namespace=None) -> int`: thin `index.delete(ids=ids, namespace=namespace)` wrapper (used by live-test cleanup).

### 3. `backend/ingestion/ingest_pinecone.py` (NEW) — orchestrator + CLI
- `ingest_markdown_files(input_dir=Path("data/markdown"), store=None, embedder=None, chunker=None, limit=None, dry_run=False) -> IngestSummary`:
  - Discover `*.md` / `*_10K.md` via `chunking.semantic_chunker.parse_entity_metadata` (skip malformed names, warn).
  - Per file: `chunker.chunk_file(path)` → chunks; batch-embed with `embedder.embed_batch([c.text ...])`; `store.upsert(vectors, chunks, source_file=path.name)` (namespace left to store default `None`; filterability comes from metadata `ticker`/`fiscal_year`).
  - `IngestSummary` dataclass: `files`, `chunks`, `upserted`, `failed` (per-file error list, batch keeps running — same pattern as `chunk_directory`).
  - `dry_run=True`: chunk + embed, log what would be upserted, no store I/O.
  - Idempotency: deterministic `chunk_id`s → re-runs overwrite the same vectors (log count).
- `main()` CLI (`python -m ingestion.ingest_pinecone` or via `backend/` path): `--input-dir`, `--limit`, `--dry-run`, `--verify` (runs `store.verify_index()` only). Prints JSON summary (matches `semantic_chunker` CLI style).
- **Guardrail deviation (document in commit):** this module calls `chunking` + `vectorstore` (normally only `rag/`/`api/` may call multiple layers); it is the Phase-6 ingestion entrypoint as specified by the task.

### 4. `.env.example` (EDIT)
- Add under Pinecone section: `PINECONE_HOST=` (optional, for self-hosted/On-Demand custom host) and `PINECONE_INDEX_NAME=investor-intelligence` (alias of `PINECONE_INDEX`).
- Comment `PINECONE_ENVIRONMENT` line as *deprecated, ignored by the code* (keep the line so existing `.env` files don't break).
- Do NOT create/modify `.env`.

### 5. Tests (NEW)
- `tests/test_ollama_embeddings.py`: fake `httpx` transport (inject a fake `client`/`transport` or monkeypatch `OllamaEmbedder._post`) — batch splitting, retry-then-success on 429/500, no retry on 400, dimension-mismatch error, `check_model_available` errors (server down / model missing).
- `tests/test_pinecone_store.py`: fake client + index handles (record `upsert`/`query`/`delete`/`describe_index` calls) injected via `PineconeStore(index=fake)`:
  - missing `PINECONE_API_KEY` → `PineconeConfigError` (message contains no secret), `PINECONE_INDEX_NAME`/`PINECONE_HOST` resolution (`host` goes to `pc.Index(...)`, never to the client), `PINECONE_ENVIRONMENT` ignored.
  - `upsert` with `Chunk` records (from `semantic_chunker`, using `FakeEmbedder`-style chunks): vectors are dicts `{"id", "values", "metadata"}` (NOT 4-tuples) and `namespace` is a top-level kwarg of the batch call; metadata keys + int types + `text` truncation; batch splitting; `chunk_id` used as ID; length-mismatch error; deterministic re-upsert (same IDs on identical chunks).
  - dimension-mismatch in describe → `PineconeConfigError` with actionable message; describe failure → warn, continue.
  - `query` filter passthrough (`filters=None` stays `None`, no `{}` substitution) + `RetrievedChunk` mapping; `delete` passthrough.
  - `similarity_search` with fake embedder: ticker only → `{"ticker": ...}`; both → both keys; neither → `filter=None` (never a dict containing `None` values, never `{}`).
- `tests/test_ingest_pinecone.py`: `tmp_path` with a synthetic `MSFT_2025.md` (page markers + headings + table), fake chunker (windowed, `embedder=None` pattern from chunker tests) + fake store/embedder: file discovery, entity metadata, dry-run (no store calls), per-file failure isolation, idempotent re-run (same chunk IDs).
- Live smoke test (gated, `skipif` like `test_ollama_llm.py`): enabled only when `PINECONE_API_KEY` is set **and** Ollama reachable **and** `nomic-embed-text` present. Upsert 2–4 synthetic chunks (short deterministic IDs like `phase6-test-<sha256[:20]>`), `query`/`similarity_search` back, assert retrieval, then `delete(ids)` to clean up. Must not write files into `data/`.

### 6. Docs (EDIT, minimal)
- `README.md`: update the `vectorstore/` layout line (mention `ollama_embeddings.py`, `ingest_pinecone.py`) if the layout block exists.
- `AGENTS.md` Phase 6 line: keep; no phase-list changes needed.
- No PRD changes; do not implement Phase 7/8/9+ features.

## Out of scope
- `api/routes/documents.py` already calls the stale `chunker.chunk(text, metadata)` API (pre-existing breakage, Phase 10 concern) — leave untouched; store back-compat keeps the `upsert(vectors, chunks, namespace=...)` shape valid.
- No namespace-strategy changes in `rag/rag_pipeline.py` (it queries without namespace, which searches all namespaces — compatible).
- No new dependencies; no Azure OpenAI; `AZURE_SQL_*` untouched.

## Execution order
1. `vectorstore/ollama_embeddings.py` + its tests.
2. Rewrite `vectorstore/pinecone_store.py` + tests (fake-index injection).
3. `ingestion/ingest_pinecone.py` + tests.
4. `.env.example` + README touch-ups.
5. Verify.

## Verification
- `python -m compileall backend tests` (clean).
- `.venv/bin/python -m pytest tests -q` (all green; live test skips gracefully without `PINECONE_API_KEY`).
- CLI dry-run on empty `data/markdown`: `cd backend && ../.venv/bin/python -m ingestion.ingest_pinecone --dry-run` → clean "0 files" summary (proves wiring without credentials).
- If `PINECONE_API_KEY` is present in env: run the live upsert→query→delete smoke check (it self-cleans synthetic vectors); report result.
- `grep -ri "azure_openai\|AZURE_OPENAI"` over `backend/`, `tests/` → zero hits (regression check).

## Risks / notes
- **Pinecone SDK v7.3.0 (mandatory compatibility):**
  - `pc = Pinecone(api_key=api_key)` WITHOUT `host` (control-plane `describe_index` must be clean); `host` goes to `pc.Index(name=..., host=host)` (or `pc.Index(index_name)` when no host).
  - `index.upsert(vectors=[{"id","values","metadata"}, ...], namespace=namespace)` — dict vectors (or 3-tuples `(id, values, metadata)`), `namespace` as a top-level kwarg. No 4-tuples.
  - `filter` dict contains only non-`None` keys; pass `filter=None` (never `{}`) when no filters are active.
- Pinecone metadata 32 KB/vector → `text` truncation (30 000 chars, logged).
- `nomic-embed-text` must be pulled (`ollama pull nomic-embed-text`) before live checks; error message says so.
- Upsert batch size 32 default, `PINECONE_UPSERT_BATCH_SIZE` override; drop it if the API rejects batches.
