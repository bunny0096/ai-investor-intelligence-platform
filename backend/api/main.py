"""FastAPI application entrypoint for the Investor Intelligence Platform.

Run locally with:
    uvicorn api.main:app --reload
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import compare, dashboard, documents, research
from api.schemas import HealthResponse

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

for router in (documents.router, dashboard.router, compare.router, research.router):
    app.include_router(router)


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version=app.version,
        services={
            "ollama": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            "ollama_llm": os.getenv("OLLAMA_LLM_MODEL", "qwen3.5:4b"),
            "pinecone": "configured" if os.getenv("PINECONE_API_KEY") else "not-configured",
            "azure_sql": "configured" if os.getenv("AZURE_SQL_SERVER") else "not-configured",
        },
    )
