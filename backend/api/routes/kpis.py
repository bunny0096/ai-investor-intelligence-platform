"""KPIs endpoint: list KPIs with optional filters."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.schemas import KPI
from api.deps import get_db
from backend.database.azure_sql import AzureSQL

router = APIRouter(prefix="/kpis", tags=["kpis"])


@router.get("", response_model=list[KPI])
def list_kpis(
    ticker: str | None = Query(None, description="Filter by ticker (e.g., TSLA)"),
    fiscal_year: int | None = Query(None, description="Filter by fiscal year (e.g., 2024)"),
    metric_name: str | None = Query(None, description="Filter by metric name (e.g., Revenue)"),
    db: AzureSQL = Depends(get_db)
) -> list[KPI]:
    """List KPIs from Azure SQL with optional filters."""
    kpis = db.get_kpis(ticker=ticker, fiscal_year=fiscal_year)

    # Apply metric_name filter if provided
    if metric_name:
        kpis = [k for k in kpis if k.get("metric_name") == metric_name]

    return [
        KPI(
            metric_name=k["metric_name"],
            value=float(k["value"]) if k["value"] is not None else 0.0,
            unit=k["unit"],
            period=k["period"],
            source_page=k["source_page"],
            confidence=k["confidence"],
        )
        for k in kpis
    ]