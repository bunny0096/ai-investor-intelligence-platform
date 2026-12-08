"""Tests for backend.vectorstore.ollama_embeddings.

Unit tests inject a duck-typed HTTP client (``.get``/``.post``) so no
network is needed. A live smoke test runs only when local Ollama with
``nomic-embed-text`` is reachable.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

import backend.vectorstore.ollama_embeddings as m
from backend.vectorstore.ollama_embeddings import OllamaEmbedder, OllamaEmbeddingError


def _vec(dim: int = 768) -> list[float]:
    return [0.01] * dim


def _embed_response(vectors: list[list[float]], status_code: int = 200) -> SimpleNamespace:
    def _json() -> dict:
        return {"embeddings": vectors}

    return SimpleNamespace(status_code=status_code, json=_json)


class FakeHttpClient:
    """Scripted .get/.post stand-in for httpx.Client."""

    def __init__(
        self,
        posts: list[Any] | None = None,
        gets: list[Any] | None = None,
    ) -> None:
        self.posts = list(posts or [])
        self.gets = list(gets or [])
        self.post_calls: list[dict[str, Any]] = []
        self.get_calls: list[str] = []

    def post(self, url: str, json: dict[str, Any] | None = None, **_: Any) -> Any:
        self.post_calls.append({"url": url, "json": json})
        out = self.posts.pop(0) if self.posts else _embed_response([_vec() for _ in (json or {}).get("input", [])])
        if isinstance(out, Exception):
            raise out
        return out

    def get(self, url: str, **_: Any) -> Any:
        self.get_calls.append(url)
        out = self.gets.pop(0) if self.gets else SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"models": [{"name": "nomic-embed-text"}]},
        )
        if isinstance(out, Exception):
            raise out
        return out


def _make_embedder(posts: list[Any] | None = None, gets: list[Any] | None = None, **ctor: Any) -> tuple[OllamaEmbedder, FakeHttpClient]:
    fake = FakeHttpClient(posts=posts, gets=gets)
    base = dict(base_url="http://localhost:11434", model="nomic-embed-text", client=fake, max_retries=3)
    base.update(ctor)
    return OllamaEmbedder(**base), fake


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(m, "_BASE_RETRY_DELAY", 0.0)
    monkeypatch.setattr(m, "_MAX_RETRY_DELAY", 0.0)


class TestBatching:
    def test_embed_batch_splits_into_batches(self):
        texts = [f"t{i}" for i in range(70)]
        embedder, fake = _make_embedder(batch_size=32)
        out = embedder.embed_batch(texts)
        assert len(out) == 70
        assert all(len(v) == 768 for v in out)
        assert len(fake.post_calls) == 3
        sizes = [len(c["json"]["input"]) for c in fake.post_calls]
        assert sizes == [32, 32, 6]
        assert all(c["url"].endswith("/api/embed") for c in fake.post_calls)
        assert all(c["json"]["model"] == "nomic-embed-text" for c in fake.post_calls)

    def test_embed_query(self):
        embedder, _ = _make_embedder()
        assert embedder.embed_query("hi") == _vec()

    def test_empty_input(self):
        embedder, fake = _make_embedder()
        assert embedder.embed_batch([]) == []
        assert fake.post_calls == []

    def test_count_mismatch_raises(self):
        embedder, _ = _make_embedder([_embed_response([_vec()])])  # 1 for 2 inputs
        with pytest.raises(OllamaEmbeddingError, match="1 embedding"):
            embedder.embed_batch(["a", "b"])


class TestDimensionValidation:
    def test_dimension_mismatch_fails_loudly(self):
        embedder, _ = _make_embedder([_embed_response([_vec(dim=128)])])
        with pytest.raises(OllamaEmbeddingError, match="128 dimensions"):
            embedder.embed_batch(["a"])

    def test_custom_expected_dimension_ok(self):
        embedder, _ = _make_embedder([_embed_response([_vec(dim=16)])], expected_dimension=16)
        assert embedder.embed_batch(["a"]) == [_vec(dim=16)]


class TestRetries:
    def test_transient_transport_error_then_success(self):
        embedder, fake = _make_embedder(
            [httpx.ConnectError("conn refused"), _embed_response([_vec()])]
        )
        assert embedder.embed_batch(["a"]) == [_vec()]
        assert len(fake.post_calls) == 2

    def test_http_500_retried_then_success(self):
        embedder, fake = _make_embedder(
            [_embed_response([], status_code=500), _embed_response([_vec()])]
        )
        assert embedder.embed_batch(["a"]) == [_vec()]
        assert len(fake.post_calls) == 2

    def test_http_429_retried(self):
        embedder, fake = _make_embedder(
            [_embed_response([], status_code=429), _embed_response([_vec()])]
        )
        assert embedder.embed_batch(["a"]) == [_vec()]
        assert len(fake.post_calls) == 2

    def test_non_retryable_4xx_fails_fast(self):
        embedder, fake = _make_embedder([_embed_response([], status_code=400)])
        with pytest.raises(OllamaEmbeddingError, match="not retried"):
            embedder.embed_batch(["a"])
        assert len(fake.post_calls) == 1

    def test_retries_exhausted_raises(self):
        embedder, fake = _make_embedder(
            [httpx.ConnectError("x"), httpx.ConnectError("y")], max_retries=2
        )
        with pytest.raises(OllamaEmbeddingError, match="after 2 attempt"):
            embedder.embed_batch(["a"])
        assert len(fake.post_calls) == 2


class TestAvailability:
    def test_happy_path(self):
        embedder, fake = _make_embedder()
        assert embedder.check_model_available() is True
        assert fake.get_calls == ["http://localhost:11434/api/tags"]

    def test_model_missing_raises_actionable_error(self):
        tags = SimpleNamespace(
            status_code=200,
            raise_for_status=lambda: None,
            json=lambda: {"models": [{"name": "qwen3.5:4b"}]},
        )
        embedder, _ = _make_embedder(gets=[tags])
        with pytest.raises(OllamaEmbeddingError, match="ollama pull nomic-embed-text"):
            embedder.check_model_available()

    def test_unreachable_server_raises_actionable_error(self):
        embedder, _ = _make_embedder(gets=[httpx.ConnectError("refused")])
        with pytest.raises(OllamaEmbeddingError, match="ollama serve"):
            embedder.check_model_available()


class TestConfig:
    def test_defaults_apply(self, monkeypatch):
        for var in (
            "OLLAMA_BASE_URL",
            "OLLAMA_EMBEDDING_MODEL",
            "OLLAMA_EMBED_BATCH_SIZE",
            "OLLAMA_EMBED_MAX_RETRIES",
        ):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(m, "_load_env_files", lambda: None)
        e = OllamaEmbedder()
        assert e.base_url == "http://localhost:11434"
        assert e.model == "nomic-embed-text"
        assert e.batch_size == 32
        assert e.expected_dimension == 768


# ---------------------------------------------------------------------------
# Live smoke test (skipped unless local Ollama + nomic-embed-text are up)
# ---------------------------------------------------------------------------
def _ollama_embeds_available() -> bool:
    m._load_env_files()
    try:
        OllamaEmbedder().check_model_available(timeout=3.0)
    except OllamaEmbeddingError:
        return False
    return True


@pytest.mark.skipif(
    not _ollama_embeds_available(),
    reason="Local Ollama with OLLAMA_EMBEDDING_MODEL not reachable",
)
def test_live_embed_batch():
    embedder = OllamaEmbedder(max_retries=2)
    vectors = embedder.embed_batch(["Revenue grew 12% in fiscal 2024."])
    assert len(vectors) == 1
    assert len(vectors[0]) == 768
