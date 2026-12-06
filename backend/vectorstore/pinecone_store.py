"""Pinecone vector store for semantic retrieval (Phase 6).

Thin wrapper around the Pinecone client. The client and index are resolved
from the environment in the constructor; no network I/O happens on import.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from pinecone import Pinecone


@dataclass
class RetrievedChunk:
    text: str
    score: float
    metadata: dict = field(default_factory=dict)


class PineconeStore:
    """Upsert embedding vectors and run similarity queries against Pinecone."""

    def __init__(self, index_name: str | None = None) -> None:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY must be set")
        self._client = Pinecone(api_key=api_key)
        self._index_name = index_name or os.getenv("PINECONE_INDEX", "investor-intelligence")

    def index(self):
        """Return the live Pinecone index handle."""
        return self._client.Index(self._index_name)

    def upsert(
        self,
        vectors: list[list[float]],
        chunks: list,
        namespace: str | None = None,
    ) -> int:
        """Embed-free upsert: vectors are passed pre-computed.

        Each chunk must expose `.id` and `.metadata` (see
        `chunking.semantic_chunker.Chunk`).
        """
        records = [
            (chunk.id, vector, namespace, _record_metadata(chunk))
            for chunk, vector in zip(chunks, vectors)
        ]
        self.index().upsert(vectors=records)
        return len(records)

    def query(
        self,
        vector: list[float],
        top_k: int = 5,
        namespace: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        response = self.index().query(
            vector=vector,
            top_k=top_k,
            namespace=namespace,
            filter=filters or {},
        )
        out: list[RetrievedChunk] = []
        for match in response.matches:
            meta = match.metadata or {}
            out.append(
                RetrievedChunk(
                    text=meta.get("text", ""),
                    score=match.score,
                    metadata=meta,
                )
            )
        return out


def _record_metadata(chunk: Any) -> dict[str, Any]:
    meta = dict(getattr(chunk, "metadata", {}) or {})
    meta["text"] = getattr(chunk, "text", "")
    meta.pop("id", None)
    return meta
