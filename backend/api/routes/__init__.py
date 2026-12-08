"""API routes module exports."""

from .compare import router as compare
from .dashboard import router as dashboard
from .documents import router as documents
from .kpis import router as kpis
from .companies import router as companies
from .research import router as research

__all__ = [
    "compare",
    "dashboard", 
    "documents",
    "kpis",
    "companies",
    "research",
]