"""Dashboard endpoint: aggregate counts across the knowledge base."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.schemas import DashboardSummary
from api.deps import get_db
from backend.database.azure_sql import AzureSQL

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/summary", response_model=DashboardSummary)
def summary(
    db: AzureSQL = Depends(get_db)
) -> dict:
    counts = db.summary_counts()
    return {
        "companies": counts.get("companies", 0),
        "documents": counts.get("documents", 0),
        "kpis": counts.get("kpis", 0),
        "top_metrics": [],
    }
