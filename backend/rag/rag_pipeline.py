"""Retrieval-augmented generation over filings (Phase 9).

Ties the pieces together: embed a query with Ollama, retrieve top-k chunks
from Pinecone, and have the local Ollama model answer using only that
context. Each answer returns the text plus its citations.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from chunking.semantic_chunker import Chunk, SemanticChunker
from llm.ollama_llm import OllamaLLMClient
from vectorstore.pinecone_store import PineconeStore

if TYPE_CHECKING:
    from database.azure_sql import AzureSQL


@dataclass
class Citation:
    text: str
    source: str
    score: float


@dataclass
class Answer:
    text: str
    citations: list[Citation] = field(default_factory=list)


def _embed_query(question: str) -> list[float]:
    """Embed a query with Ollama (Phase 5 embedding model)."""
    from langchain_ollama import OllamaEmbeddings

    model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    embeddings = OllamaEmbeddings(model=model, base_url=base_url)
    return embeddings.embed_query(question)


class RAGPipeline:
    """Answer natural-language research questions over the filing corpus."""

    def __init__(
        self,
        store: PineconeStore | None = None,
        llm: OllamaLLMClient | None = None,
        chunker: SemanticChunker | None = None,
        db: AzureSQL | None = None,
    ) -> None:
        self.store = store or PineconeStore()
        self.llm = llm or OllamaLLMClient()
        self.chunker = chunker or SemanticChunker()
        self.db = db  # Optional for KPI enrichment

    def answer(self, question: str, top_k: int = 5, ticker: str | None = None, fiscal_year: int | None = None) -> Answer:
        vector = _embed_query(question)
        filters = {"ticker": ticker} if ticker else None
        retrieved = self.store.query(vector, top_k=top_k, filters=filters)

                # Fetch KPIs from AzureSQL if available and ticker/fiscal_year are provided
        kpi_context = ""
        if self.db and ticker and fiscal_year:
            try:
                kpis = self.db.get_kpis(ticker, fiscal_year)
                if kpis:
                    kpi_context = "\nKPIs:\n" + "\n".join([f"{k['metric_name']}: {k['value']} {k['unit']}" for k in kpis])
            except Exception as e:
                # Log warning but proceed without KPIs
                pass

        # Combine Pinecone context and KPI context
        full_context = _format_context(retrieved) + ("\n" + kpi_context if kpi_context else "")
        prompt = (
            "Answer the investor question using ONLY the context below. "
            "Cite the source for each claim.\n\n"
            f"Context:\n{full_context}\n\nQuestion: {question}"
        )
        text_answer = self.llm.complete(
            prompt,
            system="You are a financial research analyst. Be precise and cite sources.",
        )
        citations = [
            Citation(
                text=r.text,
                source=_source_label(r.metadata),
                score=r.score,
            )
            for r in retrieved
        ]
        return Answer(text=text_answer, citations=citations)

    def embed_chunks(self, chunks: list[Chunk]) -> list[list[float]]:
        """Embed a batch of chunks for upsert into the store (Phase 5)."""
        from langchain_ollama import OllamaEmbeddings

        model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        embeddings = OllamaEmbeddings(model=model, base_url=base_url)
        return embeddings.embed_documents([c.text for c in chunks])


def _format_context(retrieved: list) -> str:
    blocks: list[str] = []
    for i, r in enumerate(retrieved, 1):
        blocks.append(f"[{i}] {_source_label(r.metadata)}\n{r.text}")
    return "\n\n".join(blocks)


def _source_label(metadata: dict) -> str:
    ticker = metadata.get("ticker", "unknown")
    doc = metadata.get("document", "")
    return f"{ticker} {doc}".strip()
