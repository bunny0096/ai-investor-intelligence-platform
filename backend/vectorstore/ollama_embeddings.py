"""Local Ollama embedding generation (Phases 5/6).

Generates 768-dimensional embedding vectors with the local Ollama server
(``OLLAMA_BASE_URL``, default ``http://localhost:11434``) using
``OLLAMA_EMBEDDING_MODEL`` (default ``nomic-embed-text``). This is the only
embedding source for the pipeline: no hosted/cloud embedding services.

Implements the native ``POST {OLLAMA_BASE_URL}/api/embed`` batch endpoint via
``httpx``:

* true batching (``OLLAMA_EMBED_BATCH_SIZE``, default 32),
* retry with exponential backoff + jitter on transient errors
  (connection failures, timeouts, HTTP 429/5xx); no retry on other 4xx,
* dimension validation: every vector must be 768 dims (the
  ``investor-intelligence`` index dimension) or a clear error is raised,
* model availability check via ``GET /api/tags`` with actionable errors.

The module is import-safe: no network I/O happens at import time. An optional
``client`` (``httpx.Client`` or any duck-typed object with ``get``/``post``)
can be injected for tests.
"""

from __future__ import annotations

import contextlib
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)
if not logger.handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

__all__ = [
    "OllamaEmbedder",
    "OllamaEmbeddingError",
    "EXPECTED_DIMENSION",
]

# Absolute locations so .env resolution is independent of the CWD.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_REPO_ROOT = _BACKEND_DIR.parent

DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "nomic-embed-text"
DEFAULT_BATCH_SIZE = 32
DEFAULT_MAX_RETRIES = 3
EXPECTED_DIMENSION = 768

_BASE_RETRY_DELAY = 1.5  # seconds
_MAX_RETRY_DELAY = 30.0  # seconds


class OllamaEmbeddingError(RuntimeError):
    """Embedding generation against local Ollama failed (or config is missing)."""


def _load_env_files() -> None:
    """Load repository-root and backend ``.env`` files without overriding vars."""
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is a project dependency
        return
    for candidate in (_REPO_ROOT / ".env", _BACKEND_DIR / ".env"):
        if candidate.is_file():
            # Default load_dotenv() does not override existing environment
            # variables, so explicit OS env / Docker env_file values win.
            load_dotenv(candidate)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value else default


class OllamaEmbedder:
    """Batched, retried local Ollama embedder producing 768-dim vectors."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int | None = None,
        max_retries: int | None = None,
        timeout: float = 120.0,
        expected_dimension: int = EXPECTED_DIMENSION,
        client: Any | None = None,
    ) -> None:
        _load_env_files()

        self.base_url = (base_url or _env("OLLAMA_BASE_URL", DEFAULT_BASE_URL)).rstrip("/")
        self.model = model or _env("OLLAMA_EMBEDDING_MODEL", DEFAULT_MODEL)
        self.batch_size = max(
            1, int(batch_size or _env("OLLAMA_EMBED_BATCH_SIZE", str(DEFAULT_BATCH_SIZE)))
        )
        self.max_retries = max(
            0, int(max_retries if max_retries is not None else _env("OLLAMA_EMBED_MAX_RETRIES", str(DEFAULT_MAX_RETRIES)))
        )
        self.timeout = timeout
        self.expected_dimension = expected_dimension
        self._client = client

    # -- client lifecycle -------------------------------------------------
    @contextlib.contextmanager
    def _client_context(self) -> Any:
        """Yield an HTTP client: the injected one, or a fresh httpx client."""
        if self._client is not None:
            yield self._client
            return
        with httpx.Client(timeout=self.timeout) as created:
            yield created

    # -- availability -----------------------------------------------------
    def check_model_available(self, timeout: float = 5.0) -> bool:
        """Confirm Ollama is reachable and the embedding model is pulled.

        Raises :class:`OllamaEmbeddingError` with actionable remediation when
        the server is stopped or the model is missing. Returns ``True`` on
        success.
        """
        try:
            with self._client_context() as client:
                response = client.get(f"{self.base_url}/api/tags", timeout=timeout)
                response.raise_for_status()
                available = [m.get("name") for m in response.json().get("models", [])]
        except httpx.HTTPError as exc:
            raise OllamaEmbeddingError(
                "Could not reach the local Ollama server at "
                f"{self.base_url}/api/tags ({exc.__class__.__name__}). "
                "Is Ollama running? Start it with `ollama serve` "
                f"(or set OLLAMA_BASE_URL to {self.base_url}). If it is "
                "installed via Homebrew, try `brew services start ollama`."
            ) from exc

        if not _model_available(available, self.model):
            raise OllamaEmbeddingError(
                f"Ollama is reachable at {self.base_url}, but model "
                f"'{self.model}' is not pulled. Available: {available or 'none'}. "
                f"Pull it with `ollama pull {self.model}` or set "
                "OLLAMA_EMBEDDING_MODEL to one of the available models."
            )
        return True

    # -- embedding --------------------------------------------------------
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` in batches of ``batch_size`` and return 768-dim vectors.

        Raises :class:`OllamaEmbeddingError` on exhausted retries,
        count mismatches, or a dimension mismatch (fail loudly).
        """
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = self._post_embed(batch)
            batch_vectors = payload.get("embeddings", [])
            if len(batch_vectors) != len(batch):
                raise OllamaEmbeddingError(
                    "Ollama returned "
                    f"{len(batch_vectors)} embedding(s) for {len(batch)} input(s) "
                    f"(model '{self.model}'); refusing to align mismatched vectors."
                )
            for vec in batch_vectors:
                if len(vec) != self.expected_dimension:
                    raise OllamaEmbeddingError(
                        f"Embedding dimension mismatch: model '{self.model}' "
                        f"returned {len(vec)} dimensions, expected "
                        f"{self.expected_dimension} (the investor-intelligence "
                        "index dimension). Check OLLAMA_EMBEDDING_MODEL "
                        "(expected nomic-embed-text)."
                    )
                vectors.append([float(x) for x in vec])
            logger.info(
                "Embedded %d/%d chunk(s) with Ollama '%s'.",
                min(start + self.batch_size, total),
                total,
                self.model,
            )
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query text."""
        return self.embed_batch([text])[0]

    def _post_embed(self, batch: list[str]) -> dict[str, Any]:
        """POST one batch to ``/api/embed`` with retry/backoff on transient errors."""
        attempts = max(1, self.max_retries)
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                with self._client_context() as client:
                    response = client.post(
                        f"{self.base_url}/api/embed",
                        json={"model": self.model, "input": batch},
                        timeout=self.timeout,
                    )
                status = response.status_code
                if status == 200:
                    return response.json()
                # 4xx (other than 429) is not transient: fail fast with detail.
                if status < 500 and status != 429:
                    raise OllamaEmbeddingError(
                        f"Ollama /api/embed returned HTTP {status} "
                        f"(model '{self.model}'). This is not retried; check "
                        "the Ollama version (>= 0.5 for /api/embed) and "
                        "OLLAMA_EMBEDDING_MODEL."
                    )
                last_error = OllamaEmbeddingError(f"HTTP {status}")
            except httpx.HTTPError as exc:
                last_error = exc
            if attempt >= attempts:
                break
            delay = _retry_delay(attempt)
            logger.warning(
                "Ollama embedding transient error (%s) on attempt %d/%d; "
                "retrying in %.2fs.",
                type(last_error).__name__,
                attempt,
                attempts,
                delay,
            )
            time.sleep(delay)
        raise OllamaEmbeddingError(
            f"Ollama embedding request failed after {attempts} attempt(s)."
        ) from last_error


def _model_available(available: list[str] | None, model: str) -> bool:
    """True when ``model`` is pulled, tolerating Ollama ``name:tag`` suffixes."""
    if not available:
        return False
    for name in available:
        if name == model or name.startswith(f"{model}:"):
            return True
    return False


def _retry_delay(attempt: int) -> float:
    """Exponential backoff with jitter for transient embedding failures."""
    backoff = _BASE_RETRY_DELAY * (2 ** (attempt - 1))
    jitter = random.uniform(0, 0.5)
    return min(backoff + jitter, _MAX_RETRY_DELAY)
