"""Pydantic request/response models shared by the FastAPI routes."""

from __future__ import annotations

from datetime import date, datetime
from typing import Optional

from pydantic import BaseModel, Field


class KPI(BaseModel):
    metric_name: str
    value: float
    unit: Optional[str] = None
    period: Optional[str] = None
    source_page: Optional[int] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class Company(BaseModel):
    company_id: int
    ticker: str
    name: str
    sector: Optional[str] = None
    updated_at: Optional[datetime] = None


class Document(BaseModel):
    document_id: int
    company_id: int
    ticker: str
    filing_type: str = "10-K"
    period_end: Optional[date] = None
    source_path: Optional[str] = None
    ingested_at: Optional[datetime] = None


class IngestRequest(BaseModel):
    ticker: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    source_path: str = Field(..., min_length=1)
    sector: Optional[str] = None
    filing_type: str = "10-K"
    period_end: Optional[date] = None


class IngestResponse(BaseModel):
    document: Document
    chunks: int
    kpis: list[KPI]


class ResearchQuery(BaseModel):
    question: str = Field(..., min_length=1)
    tickers: Optional[list[str]] = None
    top_k: int = Field(default=5, ge=1, le=50)


class CitedChunk(BaseModel):
    text: str
    source: str
    score: float


class ResearchResponse(BaseModel):
    answer: str
    citations: list[CitedChunk]


class CompareRequest(BaseModel):
    tickers: list[str] = Field(..., min_length=2)
    metrics: Optional[list[str]] = None
    periods: Optional[list[str]] = None


class ComparisonRow(BaseModel):
    ticker: str
    metric: str
    value: float
    period: Optional[str] = None


class CompareResponse(BaseModel):
    rows: list[ComparisonRow]
    as_of: datetime
    summary: str = ""


class DashboardSummary(BaseModel):
    companies: int
    documents: int
    kpis: int
    top_metrics: list[dict]


class HealthResponse(BaseModel):
    status: str
    version: str
    services: dict[str, str]
