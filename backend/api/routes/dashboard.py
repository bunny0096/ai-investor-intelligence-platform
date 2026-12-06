"""Dashboard endpoint: aggregate counts across the knowledge base."""

from __future__ import annotations

from fastapi import APIRouter

from api.schemas import DashboardSummary
from database.azure_sql import AzureSQL

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/summary", response_model=DashboardSummary)
def summary() -> dict:
    counts = AzureSQL().summary_counts()
    return {
        "companies": counts.get("companies", 0),
        "documents": counts.get("documents", 0),
        "kpis": counts.get("kpis", 0),
        "top_metrics": [],
    }
