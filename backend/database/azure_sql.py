"""Azure SQL persistence for KPIs and document metadata (Phase 8).

Uses SQLAlchemy + pyodbc (ODBC Driver 18 for SQL Server). The connection URL
is built from the environment; the engine is created lazily so this module is
import-safe.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def _connection_url() -> str:
    server = os.getenv("AZURE_SQL_SERVER")
    database = os.getenv("AZURE_SQL_DATABASE", "investor_intelligence")
    user = os.getenv("AZURE_SQL_USERNAME")
    password = os.getenv("AZURE_SQL_PASSWORD", "")
    if not server or not user:
        raise RuntimeError("AZURE_SQL_SERVER and AZURE_SQL_USERNAME must be set")
    return (
        f"mssql+pyodbc://{user}:{password}@{server}:1433/{database}"
        f"?driver=ODBC+Driver+18+for+SQL+Server&TrustServerCertificate=yes"
    )


class AzureSQL:
    """Thin persistence layer over the platform schema."""

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine or create_engine(_connection_url(), pool_pre_ping=True)

    def ensure_schema(self) -> None:
        """Apply `schema.sql` (idempotent)."""
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._engine.begin() as conn:
            for statement in _split_statements(sql):
                conn.execute(text(statement))

    def upsert_company(self, ticker: str, name: str, sector: str | None = None) -> int:
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO companies (ticker, name, sector) "
                    "SELECT :t, :n, :s WHERE NOT EXISTS "
                    "(SELECT 1 FROM companies WHERE ticker = :t)"
                ),
                {"t": ticker, "n": name, "s": sector},
            )
            row = conn.execute(
                text("SELECT company_id FROM companies WHERE ticker = :t"),
                {"t": ticker},
            ).fetchone()
        return row[0]

    def upsert_document(
        self,
        company_id: int,
        ticker: str,
        filing_type: str = "10-K",
        period_end: str | None = None,
        source_path: str | None = None,
    ) -> int:
        with self._engine.begin() as conn:
            row = conn.execute(
                text(
                    "SELECT document_id FROM documents "
                    "WHERE company_id = :c AND filing_type = :f "
                    "AND ((:p IS NULL AND period_end IS NULL) OR period_end = :p)"
                ),
                {"c": company_id, "f": filing_type, "p": period_end},
            ).fetchone()
            if row:
                return int(row[0])
            conn.execute(
                text(
                    "INSERT INTO documents (company_id, ticker, filing_type, period_end, source_path) "
                    "VALUES (:c, :t, :f, :p, :s)"
                ),
                {"c": company_id, "t": ticker, "f": filing_type, "p": period_end, "s": source_path},
            )
            created = conn.execute(
                text(
                    "SELECT TOP 1 document_id FROM documents "
                    "WHERE company_id = :c AND filing_type = :f ORDER BY document_id DESC"
                ),
                {"c": company_id, "f": filing_type},
            ).fetchone()
        return int(created[0])

    def insert_kpis(self, document_id: int, company_id: int, kpis: list[dict[str, Any]]) -> int:
        if not kpis:
            return 0
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO kpis (document_id, company_id, metric_name, value, unit, period, source_page, confidence) "
                    "VALUES (:d, :c, :m, :v, :u, :p, :s, :cf)"
                ),
                [
                    {
                        "d": document_id,
                        "c": company_id,
                        "m": k["metric_name"],
                        "v": k["value"],
                        "u": k.get("unit"),
                        "p": k.get("period"),
                        "s": k.get("source_page"),
                        "cf": k.get("confidence"),
                    }
                    for k in kpis
                ],
            )
        return len(kpis)

    def list_documents(self) -> list[dict[str, Any]]:
        with self._engine.connect() as conn:
            rows = conn.execute(
                text(
                    "SELECT d.document_id, d.company_id, c.ticker, d.filing_type, "
                    "d.period_end, d.source_path, d.ingested_at "
                    "FROM documents d JOIN companies c ON d.company_id = c.company_id "
                    "ORDER BY d.ingested_at DESC"
                )
            ).fetchall()
        keys = ("document_id", "company_id", "ticker", "filing_type", "period_end", "source_path", "ingested_at")
        return [dict(zip(keys, row)) for row in rows]

    def summary_counts(self) -> dict[str, int]:
        with self._engine.connect() as conn:
            def count(query: str) -> int:
                return int(conn.execute(text(query)).scalar() or 0)

            return {
                "companies": count("SELECT COUNT(*) FROM companies"),
                "documents": count("SELECT COUNT(*) FROM documents"),
                "kpis": count("SELECT COUNT(*) FROM kpis"),
            }

    def get_kpis(self, ticker: str, metric: str | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT k.metric_name, k.value, k.unit, k.period, k.confidence, d.period_end "
            "FROM kpis k JOIN documents d ON k.document_id = d.document_id "
            "JOIN companies c ON k.company_id = c.company_id "
            "WHERE c.ticker = :t"
        )
        params: dict[str, Any] = {"t": ticker}
        if metric:
            query += " AND k.metric_name = :m"
            params["m"] = metric
        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).fetchall()
        return [dict(zip(rows.keys(), row)) for row in rows]


def _split_statements(sql: str) -> list[str]:
    """Split a script into individual statements on `;` at end of line."""
    statements: list[str] = []
    buffer: list[str] = []
    for line in sql.splitlines():
        buffer.append(line)
        stripped = line.strip()
        if stripped.endswith(";") and not stripped.startswith("--"):
            stmt = "\n".join(buffer).strip()
            if stmt and stmt != ";":
                statements.append(stmt.rstrip(";"))
            buffer = []
    tail = "\n".join(buffer).strip()
    if tail:
        statements.append(tail)
    return [s for s in statements if s]
