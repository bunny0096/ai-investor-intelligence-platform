"""Pinecone vector store for semantic retrieval (Phase 6).

Stores 768-dimensional local Ollama embeddings in the
``investor-intelligence`` Pinecone index (cosine metric) and serves
similarity queries for downstream RAG.

Configuration comes from the environment (``PINECONE_*``). If the variables
are not already set, the repository-root and ``backend/`` ``.env`` files are
loaded (via ``python-dotenv``) using absolute paths derived from this module,
so it works regardless of the current working directory. The deprecated
``PINECONE_ENVIRONMENT`` variable is intentionally ignored.

Pinecone SDK 7.3.0 notes:

* The control-plane client is created WITHOUT ``host`` —
  ``Pinecone(api_key=...)`` — so ``pc.describe_index(name)`` works cleanly.
  ``host`` (optional, ``PINECONE_HOST``) is passed when creating the index
  handle: ``pc.Index(name=..., host=host)``.
* ``index.upsert()`` receives dict vectors ``{"id", "values", "metadata"}``
  (3-tuples are also accepted by the SDK; 4-tuples are not), with
  ``namespace`` as a top-level keyword.
* Query filters contain only non-``None`` keys; ``filter=None`` means "no
  filter" (never pass ``{}``).

The store is import-safe: no network I/O happens on import or in the
constructor. The Pinecone client and index handle are created lazily, and
both can be injected (``client=``, ``index=``) for tests so no real
control-plane client is ever constructed during unit tests.

Document-schema indexes are NOT supported: this store uses the vectors API,
which requires a classic (non-document) index. If the configured index was
created with a document schema, writes fail with an actionable
:class:`PineconeConfigError` telling you to recreate it as a 768-dim vectors
index.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

__all__ = [
    "PineconeStore",
    "RetrievedChunk",
    "PineconeConfigError",
    "EXPECTED_DIMENSION",
]

# Absolute locations so .env resolution is independent of the CWD.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BACKEND_DIR.parent

DEFAULT_INDEX_NAME = "investor-intelligence"
EXPECTED_DIMENSION = 768
DEFAULT_UPSERT_BATCH_SIZE = 32
_MAX_METADATA_TEXT_CHARS = 30_000  # Pinecone caps metadata at 32 KB per vector

_SCALAR_METADATA = (str, int, float, bool)


class PineconeConfigError(RuntimeError):
    """Pinecone configuration is missing or the index is incompatible.

    Messages intentionally reference variable names, never secret values.
    """


@dataclass
class RetrievedChunk:
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


def _load_env_files() -> None:
    """Load repository-root and backend ``.env`` files without overriding vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a project dependency
        return
    for candidate in (_REPO_ROOT / ".env", _BACKEND_DIR / ".env"):
        if candidate.is_file():
            load_dotenv(candidate)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value else default


def _build_client(api_key: str) -> Any:
    """Create the Pinecone control-plane client (no ``host``; see module docstring)."""
    from pinecone import Pinecone

    return Pinecone(api_key=api_key)


def _is_document_schema_error(err: Exception) -> bool:
    """True when a Pinecone 400 says the index uses a document schema."""
    text = str(err)
    return "document schema" in text or "documents API" in text


class PineconeStore:
    """Upsert embedding vectors and run similarity queries against Pinecone."""

    def __init__(
        self,
        index_name: str | None = None,
        api_key: str | None = None,
        host: str | None = None,
        index: Any | None = None,
        client: Any | None = None,
        check_dimension: bool = True,
        batch_size: int | None = None,
    ) -> None:
        _load_env_files()

        self.api_key = api_key or _env("PINECONE_API_KEY")
        if not self.api_key:
            raise PineconeConfigError(
                "PINECONE_API_KEY must be set. Add it to .env (see .env.example) "
                "or pass api_key= to PineconeStore()."
            )
        self.index_name = (
            index_name
            or _env("PINECONE_INDEX")
            or _env("PINECONE_INDEX_NAME")
            or DEFAULT_INDEX_NAME
        )
        # ``PINECONE_ENVIRONMENT`` is intentionally ignored (deprecated).
        self.host = host or _env("PINECONE_HOST") or None
        self.batch_size = max(
            1, int(batch_size or _env("PINECONE_UPSERT_BATCH_SIZE", str(DEFAULT_UPSERT_BATCH_SIZE)))
        )

        self._injected_index = index
        self._injected_client = client
        self._index_handle: Any | None = None
        self._client: Any | None = None
        self._verified = False
        self._check_dimension = check_dimension

    # -- lazy client / index handles --------------------------------------
    def _ensure_client(self) -> Any:
        """Return the control-plane client, building it at most once.

        When a client was injected (unit tests) it is used as-is; otherwise a
        real ``Pinecone(...)`` control-plane client is created WITHOUT ``host``
        (host belongs on the index handle, per SDK 7.3.0).
        """
        if self._injected_client is not None:
            return self._injected_client
        if self._client is None:
            self._client = _build_client(self.api_key)
        return self._client

    def index(self) -> Any:
        """Return the Pinecone index handle (data plane)."""
        if self._injected_index is not None:
            return self._injected_index
        if self._index_handle is None:
            client = self._ensure_client()
            if self.host:
                self._index_handle = client.Index(name=self.index_name, host=self.host)
            else:
                self._index_handle = client.Index(self.index_name)
        return self._index_handle

    # -- index validation -------------------------------------------------
    def verify_index(self) -> None:
        """Lazily verify the index dimension (768); runs once per store.

        Uses the control-plane ``describe_index`` when a client is available.
        When only an index handle was injected (unit tests), verification is
        skipped rather than building a real control-plane client. A
        dimension mismatch fails loudly; an unavailable describe call is a
        warning, not an error.
        """
        if not self._check_dimension or self._verified:
            return
        self._verified = True  # set first: never re-enter, even on failure paths

        if self._injected_index is not None and self._injected_client is None:
            logger.debug(
                "Index handle injected without a control-plane client; "
                "skipping dimension verification."
            )
            return

        description = None
        try:
            client = self._ensure_client()
            try:
                description = client.describe_index(self.index_name)
            except AttributeError:  # older client: fall back to the index handle
                handle = self.index()
                description = (
                    handle.describe_index_sync()
                    if hasattr(handle, "describe_index_sync")
                    else None
                )
        except Exception as exc:  # noqa: BLE001 - describe failures degrade, not abort
            logger.warning(
                "Could not describe Pinecone index '%s' (%s); "
                "skipping dimension check.",
                self.index_name,
                exc,
            )
            return

        dimension = (
            description.get("dimension")
            if isinstance(description, dict)
            else getattr(description, "dimension", None)
        )
        if dimension is None:
            logger.warning("Pinecone describe did not expose 'dimension'; skipping check.")
            return
        dimension = int(dimension)
        if dimension != EXPECTED_DIMENSION:
            raise PineconeConfigError(
                f"Pinecone index '{self.index_name}' has {dimension} dimensions, "
                f"expected {EXPECTED_DIMENSION} (nomic-embed-text, cosine). "
                f"Recreate it with: pinecone create-index --name {self.index_name} "
                f"--dimension {EXPECTED_DIMENSION} --metric cosine (vectors, not a "
                "document schema)."
            )
        logger.info(
            "Pinecone index '%s' verified: %d dimensions.", self.index_name, dimension
        )

    # -- upsert ------------------------------------------------------------
    def upsert(
        self,
        vectors: list[list[float]],
        chunks: list[Any],
        namespace: str | None = None,
        source_file: str | None = None,
    ) -> int:
        """Upsert pre-computed vectors for ``chunks`` with rich metadata.

        Record IDs come from ``chunk.chunk_id`` (deterministic SHA-256 from
        the semantic chunker), so re-running ingestion is idempotent: the
        same chunks overwrite the same vectors. Vectors are sent as dicts
        (``{"id", "values", "metadata"}``) in batches with a top-level
        ``namespace`` keyword, per the Pinecone SDK 7.3.0 API.
        """
        if len(vectors) != len(chunks):
            raise ValueError(
                f"vectors/chunks length mismatch: {len(vectors)} vector(s) for "
                f"{len(chunks)} chunk(s)."
            )
        self.verify_index()

        records: list[dict[str, Any]] = []
        for vector, chunk in zip(vectors, chunks):
            records.append(
                {
                    "id": _record_id(chunk),
                    "values": [float(x) for x in vector],
                    "metadata": _record_metadata(chunk, source_file),
                }
            )

        total = 0
        for i in range(0, len(records), self.batch_size):
            batch = records[i : i + self.batch_size]
            try:
                self.index().upsert(vectors=batch, namespace=namespace)
            except Exception as exc:  # noqa: BLE001 - detect the document-schema 400
                if _is_document_schema_error(exc):
                    raise PineconeConfigError(
                        f"Pinecone index '{self.index_name}' has a document schema, "
                        "so the vectors API (upsert) is rejected. This store embeds "
                        "locally with Ollama and requires a classic vectors index. "
                        "Recreate it as a non-document index: pinecone create-index "
                        f"--name {self.index_name} --dimension {EXPECTED_DIMENSION} "
                        f"--metric cosine (delete the document-schema index first)."
                    ) from exc
                raise
            total += len(batch)
            logger.info(
                "Upserted %d/%d chunk(s) into '%s' (batch %d/%d).",
                total,
                len(records),
                self.index_name,
                i // self.batch_size + 1,
                (len(records) - 1) // self.batch_size + 1,
            )
        return total

    # -- query -------------------------------------------------------------
    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        namespace: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Run a similarity query and return retrieved chunks with metadata.

        ``filters`` is passed through unchanged: equality dicts such as
        ``{"ticker": "AAPL"}``, or ``None`` when no filter is active
        (never substitute ``{}`).
        """
        self.verify_index()
        response = self.index().query(
            vector=vector, top_k=top_k, namespace=namespace, filter=filters
        )
        out: list[RetrievedChunk] = []
        for match in getattr(response, "matches", None) or []:
            meta = match.metadata or {}
            out.append(
                RetrievedChunk(
                    text=meta.get("text", ""),
                    score=match.score,
                    metadata=meta,
                )
            )
        return out

    def similarity_search(
        self,
        text: str,
        top_k: int = 5,
        ticker: str | None = None,
        fiscal_year: int | None = None,
        namespace: str | None = None,
        embedder: Any | None = None,
    ) -> list[RetrievedChunk]:
        """Embed ``text`` with local Ollama and run :meth:`query`.

        Only non-``None`` keys are added to the Pinecone ``filter`` dict;
        when no filter is active, ``None`` is passed (never ``{}``).
        """
        from vectorstore.ollama_embeddings import OllamaEmbedder

        filters: dict[str, Any] = {}
        if ticker is not None:
            filters["ticker"] = ticker
        if fiscal_year is not None:
            filters["fiscal_year"] = fiscal_year
        vector = (embedder or OllamaEmbedder()).embed_query(text)
        return self.query(
            vector,
            top_k=top_k,
            namespace=namespace,
            filters=filters or None,
        )

    # -- delete ------------------------------------------------------------
    def delete(self, ids: list[str], namespace: str | None = None) -> int:
        """Delete vectors by ID (used by live-test cleanup)."""
        ids = list(ids)
        if not ids:
            return 0
        self.index().delete(ids=ids, namespace=namespace)
        logger.info("Deleted %d vector(s) from '%s'.", len(ids), self.index_name)
        return len(ids)


def _record_id(chunk: Any) -> str:
    """Deterministic Pinecone ID: prefer the chunker's SHA-256 ``chunk_id``."""
    chunk_id = getattr(chunk, "chunk_id", None) or getattr(chunk, "id", None)
    if chunk_id:
        return str(chunk_id)
    return hashlib.sha256(str(getattr(chunk, "text", "")).encode("utf-8")).hexdigest()


def _record_metadata(chunk: Any, source_file: str | None = None) -> dict[str, Any]:
    """Build Pinecone-safe metadata (scalars only) from a chunk record."""
    record = chunk.as_record() if hasattr(chunk, "as_record") else {}
    meta: dict[str, Any] = {}
    if hasattr(chunk, "metadata") and isinstance(chunk.metadata, dict):
        meta.update(chunk.metadata)

    for key in ("ticker", "company", "section"):
        value = record.get(key, getattr(chunk, key, None))
        if value is not None:
            meta[key] = str(value)
    for key in ("fiscal_year", "page_number", "chunk_index"):
        value = record.get(key, getattr(chunk, key, None))
        if value is not None:
            meta[key] = int(value)

    text = record.get("text", getattr(chunk, "text", ""))
    if text:
        text = str(text)
        if len(text) > _MAX_METADATA_TEXT_CHARS:
            logger.warning(
                "Truncating chunk text to %d chars for Pinecone metadata "
                "(Pinecone limit is 32 KB/vector).",
                _MAX_METADATA_TEXT_CHARS,
            )
            text = text[:_MAX_METADATA_TEXT_CHARS]
        meta["text"] = text

    if source_file:
        meta["source_file"] = str(source_file)
    document = source_file or meta.get("section")
    if document:
        meta["document"] = str(document)

    # Pinecone metadata values must be str/int/float/bool.
    return {k: v for k, v in meta.items() if isinstance(v, _SCALAR_METADATA)}
