"""Comparison endpoint: line up KPIs across multiple tickers."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter

from api.schemas import CompareRequest, CompareResponse, ComparisonRow
from database.azure_sql import AzureSQL

router = APIRouter(prefix="/compare", tags=["compare"])


@router.post("", response_model=CompareResponse)
def compare(request: CompareRequest) -> CompareResponse:
    db = AzureSQL()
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
