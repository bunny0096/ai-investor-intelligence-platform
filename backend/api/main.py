"""FastAPI application entrypoint for the Investor Intelligence Platform.

Run locally with:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import os
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import compare, dashboard, documents, research, companies, kpis
from api.schemas import HealthResponse
from api.deps import get_health_status

# Load the backend-local .env (if present). Does not override variables already
# set in the environment (e.g. those injected by Docker Compose via env_file).
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    version=os.getenv("APP_NAME", "0.1.0"),
    description="End-to-end financial document intelligence pipeline.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

for router in (
        documents,
        dashboard,
        compare,
        research,
        companies,
        kpis,
    ):
    app.include_router(router, prefix="/api")


@app.get("/health", response_model=HealthResponse, tags=["health"])
@app.get("/api/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    """Fast health check with ~2s timeout per service probe (total ~2-3s)."""
    try:
        # Run health checks concurrently with timeouts
        status = get_health_status()
        
        # Determine overall status
        overall_status = "ok"
        if any(s == "error" for s in status.values()):
            overall_status = "degraded"
        if all(s == "not-configured" for s in status.values() if s != "unknown"):
            overall_status = "not-configured"
            
        return HealthResponse(
            status=overall_status,
            version=app.version,
            services=status,
        )
    except Exception as e:
        # Fast failure for health check errors
        return HealthResponse(
            status="error",
            version=app.version,
            services={
                "ollama": "error",
                "ollama_llm": "error",
                "pinecone": "error",
                "azure_sql": "error",
            },
        )


@app.get("/", tags=["root"])
def root() -> dict:
    """Root endpoint with API info."""
    return {
        "name": app.title,
        "version": app.version,
        "description": app.description,
        "docs_url": "/docs",
        "redoc_url": "/redoc",
    }
