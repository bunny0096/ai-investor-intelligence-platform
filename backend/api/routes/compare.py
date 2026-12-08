"""Comparison endpoint: line up KPIs across multiple tickers."""

from __future__ import annotations

from datetime import datetime
from typing import List

from fastapi import APIRouter, Query, Depends

from api.schemas import CompareRequest, CompareResponse, ComparisonRow
from api.deps import get_llm_client
from backend.llm.ollama_llm import OllamaLLMClient
from api.deps import get_db
from backend.database.azure_sql import AzureSQL

router = APIRouter(prefix="/compare", tags=["compare"])


@router.get("", response_model=CompareResponse)
def compare_get(
    tickers: List[str] = Query(..., description="Comma-separated tickers (e.g., TSLA,AAPL)"),
    fiscal_year: int | None = Query(None, description="Optional fiscal year filter"),
    metric_name: str | None = Query(None, description="Optional metric name filter"),
    db: AzureSQL = Depends(get_db)
) -> CompareResponse:
    """Compare KPIs across tickers using query parameters."""
    rows: list[ComparisonRow] = []
    for ticker in tickers:
        kpis = db.get_kpis(ticker=ticker, fiscal_year=fiscal_year)
        if metric_name:
            kpis = [k for k in kpis if k.get("metric_name") == metric_name]
        for kpi in kpis:
            rows.append(
                ComparisonRow(
                    ticker=ticker,
                    metric=kpi.get("metric_name", metric_name or ""),
                    value=float(kpi.get("value", 0.0)),
                    period=kpi.get("period"),
                )
            )
    return CompareResponse(rows=rows, as_of=datetime.utcnow())


@router.post("", response_model=CompareResponse)
def compare_post(
    request: CompareRequest,
    db: AzureSQL = Depends(get_db)
) -> CompareResponse:
    """Compare KPIs across tickers using JSON body."""
    rows: list[ComparisonRow] = []
    metrics = request.metrics or []
    for ticker in request.tickers:
        for metric in metrics:
            for kpi in db.get_kpis(ticker, metric):
                rows.append(
                    ComparisonRow(
                        ticker=ticker,
                        metric=kpi.get("metric_name", metric),
                        value=float(kpi.get("value", 0.0)),
                        period=kpi.get("period"),
                    )
                )
        if not metrics:
            for kpi in db.get_kpis(ticker):
                rows.append(
                    ComparisonRow(
                        ticker=ticker,
                        metric=kpi.get("metric_name", ""),
                        value=float(kpi.get("value", 0.0)),
                        period=kpi.get("period"),
                    )
                )
    return CompareResponse(rows=rows, as_of=datetime.utcnow())
