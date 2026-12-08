"""Tests for backend.vectorstore.pinecone_store.

Unit tests inject fake Pinecone client/index handles (``client=``,
``index=``) so no network, credentials, or real control-plane client are
ever constructed. A live smoke test runs only when ``PINECONE_API_KEY`` is
set and local Ollama embedding is available; it self-cleans its synthetic
vectors.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

import backend.vectorstore.pinecone_store as m
from backend.chunking.semantic_chunker import Chunk
from backend.vectorstore.pinecone_store import (
    PineconeConfigError,
    PineconeStore,
    RetrievedChunk,
)


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
def _vec(dim: int = 768, value: float = 0.01) -> list[float]:
    return [value] * dim


class FakeIndex:
    """Records Pinecone data-plane calls."""

    def __init__(self, matches: list[SimpleNamespace] | None = None) -> None:
        self.upserts: list[dict[str, Any]] = []
        self.queries: list[dict[str, Any]] = []
        self.deletes: list[tuple[list[str], str | None]] = []
        self._matches = matches or []

    def upsert(self, vectors: Any, namespace: str | None = None, **_: Any) -> Any:
        self.upserts.append({"vectors": list(vectors), "namespace": namespace})
        return SimpleNamespace(status=200)

    def query(self, vector: Any = None, top_k: int = 5, namespace: str | None = None,
              filter: Any = None, **_: Any) -> Any:
        self.queries.append(
            {"vector": vector, "top_k": top_k, "namespace": namespace, "filter": filter}
        )
        return SimpleNamespace(matches=self._matches)

    def delete(self, ids: list[str], namespace: str | None = None, **_: Any) -> int:
        self.deletes.append((list(ids), namespace))
        return len(ids)

    def describe_index_sync(self) -> dict[str, Any]:
        return {"dimension": 768, "metric": "cosine"}


class FakeClient:
    """Records control-plane calls; stands in for ``pinecone.Pinecone``."""

    def __init__(
        self,
        index: FakeIndex | None = None,
        describe: Any = {"dimension": 768, "metric": "cosine"},
    ) -> None:
        self.index = index or FakeIndex()
        self._describe = describe
        self.index_calls: list[dict[str, Any]] = []
        self.describe_calls: list[str] = []
        self.created: list[str] = []

    def Index(self, *args: Any, **kwargs: Any) -> Any:
        self.index_calls.append({"args": args, "kwargs": kwargs})
        return self.index

    def describe_index(self, name: str) -> Any:
        self.describe_calls.append(name)
        if isinstance(self._describe, Exception):
            raise self._describe
        return self._describe


def _chunk(index: int = 0, **overrides: Any) -> Chunk:
    base = dict(
        chunk_id=f"{index:064d}",
        company="Microsoft",
        ticker="MSFT",
        fiscal_year=2024,
        section="Revenue",
        page_number=1,
        text=f"Revenue text {index}.",
        chunk_index=index,
    )
    base.update(overrides)
    return Chunk(**base)


def _make_store(**ctor: Any) -> tuple[PineconeStore, Any]:
    """Build a store with injected index handle; returns (store, fake index)."""
    index = ctor.pop("index", None) or FakeIndex()
    store = PineconeStore(api_key="unit-test-key", index=index, **ctor)
    return store, index


@pytest.fixture(autouse=True)
def _hermetic_env(monkeypatch):
    """Keep construction deterministic: no .env loading, no PINECONE_* env vars.

    Individual tests may ``monkeypatch.setenv`` specific variables after this
    fixture has cleared the slate.
    """
    for var in (
        "PINECONE_API_KEY",
        "PINECONE_INDEX",
        "PINECONE_INDEX_NAME",
        "PINECONE_HOST",
        "PINECONE_ENVIRONMENT",
        "PINECONE_UPSERT_BATCH_SIZE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(m, "_load_env_files", lambda: None)


# ---------------------------------------------------------------------------
# config
# ---------------------------------------------------------------------------
class TestConfig:
    def test_missing_api_key_raises_actionable_error(self, monkeypatch):
        monkeypatch.delenv("PINECONE_API_KEY", raising=False)
        monkeypatch.setattr(m, "_load_env_files", lambda: None)
        with pytest.raises(PineconeConfigError) as excinfo:
            PineconeStore()
        msg = str(excinfo.value)
        assert "PINECONE_API_KEY" in msg
        assert "unit-test-key" not in msg  # no secret leakage

    def test_index_name_resolves_env_variants(self, monkeypatch):
        for var in ("PINECONE_INDEX", "PINECONE_INDEX_NAME", "PINECONE_HOST",
                    "PINECONE_ENVIRONMENT"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setattr(m, "_load_env_files", lambda: None)
        store = PineconeStore(api_key="unit-test-key", index=FakeIndex())
        assert store.index_name == "investor-intelligence"  # default

        monkeypatch.setenv("PINECONE_INDEX_NAME", "alias-index")
        store = PineconeStore(api_key="unit-test-key", index=FakeIndex())
        assert store.index_name == "alias-index"

        monkeypatch.setenv("PINECONE_INDEX", "primary-index")
        store = PineconeStore(api_key="unit-test-key", index=FakeIndex())
        assert store.index_name == "primary-index"  # PINECONE_INDEX wins

        # Deprecated PINECONE_ENVIRONMENT is ignored.
        monkeypatch.setenv("PINECONE_ENVIRONMENT", "us-west1-gcp-free")
        store = PineconeStore(api_key="unit-test-key", index=FakeIndex())
        assert store.index_name == "primary-index"

    def test_host_env_resolution(self, monkeypatch):
        monkeypatch.setenv("PINECONE_HOST", "https://custom.example.com")
        store = PineconeStore(api_key="unit-test-key", index=FakeIndex())
        assert store.host == "https://custom.example.com"

    def test_index_arg_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("PINECONE_INDEX", "env-index")
        store = PineconeStore(index_name="arg-index", api_key="unit-test-key", index=FakeIndex())
        assert store.index_name == "arg-index"


# ---------------------------------------------------------------------------
# upsert
# ---------------------------------------------------------------------------
class TestUpsert:
    def test_upsert_dict_vectors_and_metadata(self):
        chunks = [_chunk(i) for i in range(3)]
        store, index = _make_store(index=FakeIndex())
        n = store.upsert([_vec() for _ in chunks], chunks, namespace="MSFT")

        assert n == 3
        assert len(index.upserts) == 1
        call = index.upserts[0]
        assert call["namespace"] == "MSFT"
        records = call["vectors"]
        assert all(isinstance(r, dict) for r in records)  # dict vectors, not 4-tuples
        assert all(set(r) == {"id", "values", "metadata"} for r in records)
        assert [r["id"] for r in records] == [c.chunk_id for c in chunks]
        assert all(len(r["values"]) == 768 for r in records)

        meta = records[0]["metadata"]
        assert meta["ticker"] == "MSFT"
        assert meta["company"] == "Microsoft"
        assert meta["fiscal_year"] == 2024 and isinstance(meta["fiscal_year"], int)
        assert meta["section"] == "Revenue"
        assert meta["page_number"] == 1 and isinstance(meta["page_number"], int)
        assert meta["chunk_index"] == 0 and isinstance(meta["chunk_index"], int)
        assert meta["text"] == "Revenue text 0."
        assert "id" not in meta

    def test_source_file_and_document_alias(self):
        chunks = [_chunk(0)]
        store, index = _make_store(index=FakeIndex())
        store.upsert([_vec()], chunks, source_file="MSFT_2024.md")
        meta = index.upserts[0]["vectors"][0]["metadata"]
        assert meta["source_file"] == "MSFT_2024.md"
        assert meta["document"] == "MSFT_2024.md"

    def test_document_falls_back_to_section(self):
        store, index = _make_store(index=FakeIndex())
        store.upsert([_vec()], [_chunk(0)])
        meta = index.upserts[0]["vectors"][0]["metadata"]
        assert meta["document"] == "Revenue"

    def test_batch_splitting(self):
        chunks = [_chunk(i) for i in range(5)]
        store, index = _make_store(index=FakeIndex(), batch_size=2)
        assert store.upsert([_vec() for _ in chunks], chunks) == 5
        sizes = [len(c["vectors"]) for c in index.upserts]
        assert sizes == [2, 2, 1]

    def test_length_mismatch_raises(self):
        store, _ = _make_store(index=FakeIndex())
        with pytest.raises(ValueError, match="length mismatch"):
            store.upsert([_vec()], [_chunk(0), _chunk(1)])

    def test_reupsert_is_deterministic(self):
        chunks = [_chunk(i) for i in range(2)]
        store, index = _make_store(index=FakeIndex())
        store.upsert([_vec() for _ in chunks], chunks)
        first_ids = [r["id"] for r in index.upserts[0]["vectors"]]
        store.upsert([_vec() for _ in chunks], chunks)  # re-run
        second_ids = [r["id"] for r in index.upserts[1]["vectors"]]
        assert first_ids == second_ids

    def test_text_truncated_to_metadata_limit(self):
        long_text = "x" * 40_000
        chunks = [_chunk(0, text=long_text)]
        store, index = _make_store(index=FakeIndex())
        store.upsert([_vec()], chunks)
        meta = index.upserts[0]["vectors"][0]["metadata"]
        assert len(meta["text"]) == 30_000


# ---------------------------------------------------------------------------
# verify_index (dimension check)
# ---------------------------------------------------------------------------
class TestVerifyIndex:
    def test_dimension_mismatch_fails_loudly(self):
        client = FakeClient(index=FakeIndex(), describe={"dimension": 512})
        store = PineconeStore(api_key="unit-test-key", client=client, index=None)
        with pytest.raises(PineconeConfigError) as excinfo:
            store.upsert([_vec()], [_chunk(0)])
        msg = str(excinfo.value)
        assert "512" in msg and "768" in msg

    def test_describe_failure_warns_and_continues(self):
        client = FakeClient(index=FakeIndex(), describe=RuntimeError("control plane down"))
        store = PineconeStore(api_key="unit-test-key", client=client, index=None)
        assert store.upsert([_vec()], [_chunk(0)]) == 1

    def test_check_dimension_disabled_skips_describe(self):
        client = FakeClient(index=FakeIndex(), describe={"dimension": 512})
        store = PineconeStore(api_key="unit-test-key", client=client, check_dimension=False)
        store.upsert([_vec()], [_chunk(0)])
        assert client.describe_calls == []

    def test_index_only_injection_skips_verification(self):
        store, index = _make_store(index=FakeIndex())  # no client injected
        store.verify_index()
        assert index.upserts == []  # verify did not touch the data plane

    def test_host_goes_to_index_handle_not_client(self):
        client = FakeClient(index=FakeIndex())
        store = PineconeStore(api_key="unit-test-key", host="https://custom.example.com",
                              client=client, index=None)
        store.upsert([_vec()], [_chunk(0)])
        assert client.index_calls[0]["kwargs"] == {
            "name": "investor-intelligence",
            "host": "https://custom.example.com",
        }

    def test_no_host_uses_positional_index_name(self):
        client = FakeClient(index=FakeIndex())
        store = PineconeStore(api_key="unit-test-key", client=client, index=None)
        store.upsert([_vec()], [_chunk(0)])
        call = client.index_calls[0]
        assert call["args"] == ("investor-intelligence",)
        assert "host" not in call["kwargs"]


# ---------------------------------------------------------------------------
# query / similarity_search / delete
# ---------------------------------------------------------------------------
def _matches() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(id="a", score=0.91, metadata={"text": "Revenue up.", "ticker": "MSFT"}),
        SimpleNamespace(id="b", score=0.84, metadata={"text": "Debt flat.", "ticker": "MSFT"}),
    ]


class TestQuery:
    def test_query_maps_retrieved_chunks(self):
        store, index = _make_store(index=FakeIndex(matches=_matches()))
        out = store.query(_vec(), top_k=2, filters={"ticker": "MSFT"})
        assert len(out) == 2
        assert isinstance(out[0], RetrievedChunk)
        assert out[0].text == "Revenue up."
        assert out[0].score == 0.91
        assert out[0].metadata["ticker"] == "MSFT"
        assert index.queries[0]["filter"] == {"ticker": "MSFT"}

    def test_query_none_filter_stays_none(self):
        store, index = _make_store(index=FakeIndex(matches=_matches()))
        store.query(_vec(), filters=None)
        assert index.queries[0]["filter"] is None


class TestSimilaritySearch:
    class FakeEmbedder:
        def embed_query(self, text: str) -> list[float]:
            return _vec(value=0.02)

    def test_ticker_only_filter(self):
        store, index = _make_store(index=FakeIndex(matches=_matches()))
        out = store.similarity_search("revenue?", ticker="MSFT", embedder=self.FakeEmbedder())
        assert len(out) == 2
        assert index.queries[0]["filter"] == {"ticker": "MSFT"}

    def test_both_filters(self):
        store, index = _make_store(index=FakeIndex(matches=_matches()))
        store.similarity_search(
            "revenue?", ticker="MSFT", fiscal_year=2024, embedder=self.FakeEmbedder()
        )
        assert index.queries[0]["filter"] == {"ticker": "MSFT", "fiscal_year": 2024}

    def test_no_filters_passes_none_not_empty_dict(self):
        store, index = _make_store(index=FakeIndex(matches=_matches()))
        store.similarity_search("revenue?", embedder=self.FakeEmbedder())
        assert index.queries[0]["filter"] is None


class TestDelete:
    def test_delete_passthrough(self):
        store, index = _make_store(index=FakeIndex())
        assert store.delete(["a", "b"], namespace="MSFT") == 2
        assert index.deletes == [(["a", "b"], "MSFT")]

    def test_delete_empty_is_noop(self):
        store, index = _make_store(index=FakeIndex())
        assert store.delete([]) == 0
        assert index.deletes == []


# ---------------------------------------------------------------------------
# Live smoke test (skipped unless PINECONE_API_KEY + local Ollama are usable)
# ---------------------------------------------------------------------------
def _live_ready() -> bool:
    import os
    from pathlib import Path

    # The autouse hermetic fixture disables module .env loading; load .env
    # explicitly (without overriding real env vars) so live runs still work.
    try:
        from dotenv import load_dotenv

        root = Path(__file__).resolve().parents[1]
        load_dotenv(root / ".env")
        load_dotenv(root / "backend" / ".env")
    except ImportError:  # pragma: no cover
        pass
    if not os.environ.get("PINECONE_API_KEY"):
        return False
    from backend.vectorstore.ollama_embeddings import OllamaEmbedder, OllamaEmbeddingError

    try:
        OllamaEmbedder().check_model_available(timeout=3.0)
    except OllamaEmbeddingError:
        return False
    return True


@pytest.mark.skipif(
    not _live_ready(),
    reason="Pinecone credentials and/or local Ollama embeddings not available",
)
def test_live_upsert_query_delete() -> None:
    import hashlib

    from backend.vectorstore.ollama_embeddings import OllamaEmbedder

    embedder = OllamaEmbedder()
    texts = [
        "TESTCO reported record revenue in the fiscal year. Net income also rose.",
        "TESTCO debt levels remained stable with modest interest expense.",
    ]
    chunks = [
        Chunk(
            chunk_id=f"phase6-test-{hashlib.sha256(t.encode()).hexdigest()[:20]}",
            company="Test Corp",
            ticker="TESTCO",
            fiscal_year=2025,
            section="Live Test",
            page_number=1,
            text=t,
            chunk_index=i,
        )
        for i, t in enumerate(texts)
    ]
    ids = [c.chunk_id for c in chunks]
    store = PineconeStore()

    vectors = embedder.embed_batch(texts)
    try:
        try:
            store.upsert(vectors, chunks, source_file="phase6-live-test.md")
        except PineconeConfigError as exc:
            # The live index may have been created with a document schema,
            # which the vectors API (this store) cannot write to.
            if "document schema" in str(exc):
                pytest.skip(
                    "Live Pinecone index 'investor-intelligence' uses a document "
                    "schema; the vectors-API store cannot upsert into it. Recreate "
                    "the index as a 768-dim vectors index to run this live check."
                )
            raise

        matches = store.similarity_search("TESTCO revenue", top_k=2, ticker="TESTCO")
        assert matches, "expected at least one retrieved chunk"
        assert matches[0].metadata.get("ticker") == "TESTCO"
        assert matches[0].metadata.get("fiscal_year") == 2025
    finally:
        try:
            store.delete(ids)  # clean up synthetic vectors
        except Exception:
            pass
