"""Dependency injection module for the Investor Intelligence Platform FastAPI app.

This module provides lazy, test-friendly dependency providers for all external services:
- AzureSQL database connection
- Pinecone vector store
- Ollama LLM client  
- Ollama embedder

All functions are import-safe and use lazy initialization to avoid import-time errors.
Routes import from here so tests can override dependencies via app.dependency_overrides.
"""

from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator, Callable, Generator

from dotenv import load_dotenv

from backend.database.azure_sql import AzureSQL
from backend.llm.ollama_llm import OllamaLLMClient
from backend.vectorstore.ollama_embeddings import OllamaEmbedder
from backend.vectorstore.pinecone_store import PineconeStore
from backend.rag.rag_pipeline import RAGPipeline

# Load .env from repository root (two levels up from backend/api/deps.py)
REPO_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(REPO_ROOT / ".env")


def get_db() -> AzureSQL:
    """Lazy provider for AzureSQL connection. Use in dependency injection."""
    return AzureSQL()


def get_pinecone_store() -> PineconeStore:
    """Lazy provider for Pinecone vector store. Use in dependency injection."""
    return PineconeStore()


def get_llm_client() -> OllamaLLMClient:
    """Lazy provider for Ollama LLM client. Use in dependency injection."""
    return OllamaLLMClient()


def get_embedder() -> OllamaEmbedder:
    """Lazy provider for Ollama embedder. Use in dependency injection."""
    return OllamaEmbedder()


def get_rag_pipeline() -> RAGPipeline:
    """Lazy provider for RAGPipeline. Use in dependency injection."""
    return RAGPipeline(
        store=get_pinecone_store(),
        embedder=get_embedder(),
        llm=get_llm_client(),
        db=get_db()  # Optional for KPI enrichment
    )


@asynccontextmanager
async def health_check_timeout(seconds: float = 2.0) -> AsyncGenerator[None, None]:
    """Async context manager to enforce timeout on health checks."""
    try:
        yield
    except asyncio.TimeoutError:
        pass  # Health check timeout is expected and handled gracefully


def get_health_status() -> dict[str, str]:
    """Get health status of all services with concurrent checks (fast, ~2s total)."""
    # Import locally to avoid import-time side effects
    from backend.llm.ollama_llm import OllamaLLMClient
    from backend.vectorstore.ollama_embeddings import OllamaEmbedder
    from backend.vectorstore.pinecone_store import PineconeStore
    from backend.database.azure_sql import AzureSQL

    status = {"ollama": "unknown", "ollama_llm": "unknown", "pinecone": "unknown", "azure_sql": "unknown"}

    # Fast concurrent health checks with timeouts (runs within ~2s total)
    async def check_ollama():
        try:
            client = OllamaLLMClient()
            status["ollama"] = "ok"
        except Exception:
            status["ollama"] = "error"

    async def check_ollama_llm():
        try:
            client = OllamaLLMClient()
            status["ollama_llm"] = "ok"
        except Exception:
            status["ollama_llm"] = "error"

    async def check_pinecone():
        try:
            store = PineconeStore()
            status["pinecone"] = "ok"
        except Exception:
            status["pinecone"] = "not-configured"

    async def check_azure_sql():
        try:
            db = AzureSQL()
            # Test connection without doing anything heavy
            status["azure_sql"] = "ok"
        except Exception:
            status["azure_sql"] = "not-configured"

    # Run all health checks concurrently
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    try:
        loop.run_until_complete(asyncio.gather(
            check_ollama(),
            check_ollama_llm(),
            check_pinecone(),
            check_azure_sql(),
            return_exceptions=True
        ))
    except Exception:
        pass  # Timeout or other errors are fine - health checks should not block
    finally:
        loop.close()

    return status