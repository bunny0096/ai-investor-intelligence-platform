"""Azure SQL persistence for KPIs and document metadata (Phase 8).

Uses SQLAlchemy + pyodbc (ODBC Driver 18 for SQL Server). The connection URL
is built from the environment; the engine is created lazily so this module is
import-safe.
"""

from __future__ import annotations

import json
import os
import urllib.parse
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.engine import URL

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def _connection_url() -> str:
    # Load .env from repository root (two levels up from backend/database/)
    repo_root = Path(__file__).resolve().parents[2]
    load_dotenv(repo_root / ".env")

    server = os.getenv("AZURE_SQL_SERVER")
    database = os.getenv("AZURE_SQL_DATABASE", "investor_intelligence")
    user = os.getenv("AZURE_SQL_USERNAME")
    password = os.getenv("AZURE_SQL_PASSWORD", "")
    driver = os.getenv("AZURE_SQL_DRIVER", "ODBC Driver 18 for SQL Server")

    if not server:
        raise RuntimeError("AZURE_SQL_SERVER must be set")
    if not user:
        raise RuntimeError("AZURE_SQL_USERNAME must be set")
    if not password:
        raise RuntimeError("AZURE_SQL_PASSWORD must be set")

    # Use SQLAlchemy URL.create for safe encoding of special characters in password
    try:
        url = URL.create(
            "mssql+pyodbc",
            username=user,
            password=password,
            host=server,
            port=1433,
            database=database,
            query={
                "driver": driver,
                "TrustServerCertificate": "yes",
            },
        )
        return str(url)
    except Exception as e:
        raise RuntimeError(
            f"Failed to build Azure SQL connection URL: {e}. "
            f"Ensure ODBC Driver 18 for SQL Server is installed. "
            f"On macOS: brew install unixodbc && brew install --cask microsoft-odbc"
        ) from e


class AzureSQL:
    """Thin persistence layer over the platform schema."""

    def __init__(self, engine: Engine | None = None) -> None:
        self._engine = engine or create_engine(_connection_url(), pool_pre_ping=True)

    def ensure_schema(self) -> None:
        """Apply schema.sql with idempotent ALTER TABLE migrations for existing tables."""
        sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self._engine.begin() as conn:
            # First apply base schema (CREATE TABLE IF NOT EXISTS)
            for statement in _split_statements(sql):
                conn.execute(text(statement))

            # Idempotent migrations for existing kpis table
            conn.execute(text("""
                IF OBJECT_ID('dbo.kpis', 'U') IS NOT NULL
                BEGIN
                    -- Make document_id and company_id nullable
                    IF COL_LENGTH('dbo.kpis', 'document_id') IS NOT NULL
                        AND COL_LENGTH('dbo.kpis', 'document_id') IS NOT NULL
                        AND COL_LENGTH('dbo.kpis', 'document_id') IS NOT NULL
                    BEGIN
                        ALTER TABLE dbo.kpis ALTER COLUMN document_id INT NULL
                        ALTER TABLE dbo.kpis ALTER COLUMN company_id INT NULL
                    END

                    -- Make value nullable
                    IF COL_LENGTH('dbo.kpis', 'value') IS NOT NULL
                    BEGIN
                        ALTER TABLE dbo.kpis ALTER COLUMN value FLOAT NULL
                    END

                    -- Add new columns if missing
                    IF COL_LENGTH('dbo.kpis', 'ticker') IS NULL
                        ALTER TABLE dbo.kpis ADD ticker VARCHAR(10) NOT NULL DEFAULT 'UNKNOWN'
                    IF COL_LENGTH('dbo.kpis', 'fiscal_year') IS NULL
                        ALTER TABLE dbo.kpis ADD fiscal_year INT NOT NULL DEFAULT 0
                    IF COL_LENGTH('dbo.kpis', 'currency') IS NULL
                        ALTER TABLE dbo.kpis ADD currency VARCHAR(8) NOT NULL DEFAULT 'USD'
                    IF COL_LENGTH('dbo.kpis', 'derived') IS NULL
                        ALTER TABLE dbo.kpis ADD derived BIT NOT NULL DEFAULT 0
                    IF COL_LENGTH('dbo.kpis', 'value_display') IS NULL
                        ALTER TABLE dbo.kpis ADD value_display NVARCHAR(64) NULL
                    IF COL_LENGTH('dbo.kpis', 'scale') IS NULL
                        ALTER TABLE dbo.kpis ADD scale VARCHAR(32) NULL
                    IF COL_LENGTH('dbo.kpis', 'citations_json') IS NULL
                        ALTER TABLE dbo.kpis ADD citations_json NVARCHAR(MAX) NULL
                    IF COL_LENGTH('dbo.kpis', 'updated_at') IS NULL
                        ALTER TABLE dbo.kpis ADD updated_at DATETIME2 NOT NULL DEFAULT SYSUTCDATETIME()

                    -- Drop legacy unique constraint on (document_id, metric_name, period) if exists
                    IF EXISTS (
                        SELECT 1 
                        FROM sys.indexes i
                        JOIN sys.index_columns ic ON i.object_id = ic.object_id AND i.index_id = ic.index_id
                        JOIN sys.columns c ON ic.object_id = c.object_id AND ic.column_id = c.column_id
                        WHERE i.object_id = OBJECT_ID('dbo.kpis') 
                        AND i.is_unique = 1
                        AND c.name IN ('document_id', 'metric_name', 'period')
                    )
                    BEGIN
                        DECLARE @index_name NVARCHAR(128)
                        SELECT TOP 1 @index_name = i.name
                        FROM sys.indexes i
                        JOIN sys.index_columns ic ON i.object_id = ic.object_id AND i.index_id = ic.index_id
                        JOIN sys.columns c ON ic.object_id = c.object_id AND ic.column_id = c.column_id
                        WHERE i.object_id = OBJECT_ID('dbo.kpis') 
                        AND i.is_unique = 1
                        AND c.name IN ('document_id', 'metric_name', 'period')
                        IF @index_name IS NOT NULL
                            EXEC('DROP INDEX ' + QUOTENAME(@index_name) + ' ON dbo.kpis')
                    END

                    -- Add new unique constraint on (ticker, fiscal_year, metric_name)
                    IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE object_id = OBJECT_ID('dbo.kpis') AND is_unique = 1 AND name = 'uq_kpis_ticker_fiscal_year_metric')
                        ALTER TABLE dbo.kpis ADD CONSTRAINT uq_kpis_ticker_fiscal_year_metric UNIQUE (ticker, fiscal_year, metric_name)
                END
            """))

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

    def upsert_kpis(self, kpis: list[dict[str, Any]]) -> int:
        """Idempotent upsert of KPIs keyed by (ticker, fiscal_year, metric_name)."""
        if not kpis:
            return 0

        upsert_sql = """
        MERGE INTO kpis AS target
        USING (VALUES
            (:kpi_id, :document_id, :company_id, :ticker, :fiscal_year, :metric_name, :value, :unit, :period, :source_page, :confidence, :currency, :derived, :value_display, :scale, :citations_json)
        ) AS source (
            kpi_id, document_id, company_id, ticker, fiscal_year, metric_name, value, unit, period, source_page, confidence, currency, derived, value_display, scale, citations_json
        )
        ON target.ticker = source.ticker 
           AND target.fiscal_year = source.fiscal_year 
           AND target.metric_name = source.metric_name
        WHEN MATCHED THEN
            UPDATE SET
                document_id = COALESCE(source.document_id, target.document_id),
                company_id = COALESCE(source.company_id, target.company_id),
                value = source.value,
                unit = source.unit,
                period = source.period,
                source_page = source.source_page,
                confidence = source.confidence,
                currency = source.currency,
                derived = source.derived,
                value_display = source.value_display,
                scale = source.scale,
                citations_json = source.citations_json,
                updated_at = SYSUTCDATETIME()
        WHEN NOT MATCHED THEN
            INSERT (
                document_id, company_id, ticker, fiscal_year, metric_name, value, unit, period, source_page, confidence, currency, derived, value_display, scale, citations_json, updated_at
            )
            VALUES (
                source.document_id, source.company_id, source.ticker, source.fiscal_year, source.metric_name, source.value, source.unit, source.period, source.source_page, source.confidence, source.currency, source.derived, source.value_display, source.scale, source.citations_json, SYSUTCDATETIME()
            );
        """

        params = []
        for k in kpis:
            params.append({
                "kpi_id": k.get("kpi_id"),  # not used but kept for compatibility
                "document_id": k.get("document_id"),
                "company_id": k.get("company_id"),
                "ticker": k.get("ticker"),
                "fiscal_year": k.get("fiscal_year"),
                "metric_name": k["metric_name"],
                "value": k.get("value"),  # can be None
                "unit": k.get("unit"),
                "period": k.get("period"),
                "source_page": k.get("source_page"),
                "confidence": k.get("confidence"),
                "currency": k.get("currency", "USD"),
                "derived": 1 if k.get("derived", False) else 0,
                "value_display": k.get("value_display"),
                "scale": k.get("scale"),
                "citations_json": json.dumps(k.get("citations", [])) if k.get("citations") is not None else None,
            })

        with self._engine.begin() as conn:
            for param in params:
                conn.execute(text(upsert_sql), param)

        return len(kpis)

    def insert_kpis(self, document_id: int, company_id: int, kpis: list[dict[str, Any]]) -> int:
        """Backward-compatible wrapper for documents.py."""
        if not kpis:
            return 0
        # Enrich KPIs with document_id/company_id and missing fiscal_year/ticker from period
        enriched = []
        for k in kpis:
            enriched_k = dict(k)
            enriched_k["document_id"] = document_id
            enriched_k["company_id"] = company_id
            # Extract fiscal_year from period if missing (e.g., "FY2024" -> 2024)
            if "fiscal_year" not in enriched_k and "period" in enriched_k:
                period = enriched_k["period"]
                if period and period.startswith("FY") and len(period) >= 5:
                    try:
                        enriched_k["fiscal_year"] = int(period[2:])
                    except ValueError:
                        pass
            # Ensure ticker is present (should be from documents.py)
            if "ticker" not in enriched_k:
                # TODO: could look up from companies table, but documents.py should provide
                enriched_k["ticker"] = "UNKNOWN"
            enriched.append(enriched_k)
        return self.upsert_kpis(enriched)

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

    def get_kpis(self, ticker: str | None = None, fiscal_year: int | None = None) -> list[dict[str, Any]]:
        query = (
            "SELECT k.kpi_id, k.ticker, k.fiscal_year, k.metric_name, k.value, k.unit, k.period, "
            "k.source_page, k.confidence, k.currency, k.derived, k.value_display, k.scale, k.citations_json, k.updated_at, "
            "d.document_id, d.company_id, d.filing_type, d.period_end, d.source_path, d.ingested_at, "
            "c.company_id AS c_company_id, c.name AS company_name, c.sector, c.updated_at AS c_updated_at "
            "FROM kpis k "
            "JOIN documents d ON k.document_id = d.document_id "
            "JOIN companies c ON k.company_id = c.company_id "
            "WHERE 1=1"
        )
        params: dict[str, Any] = {}
        if ticker:
            query += " AND k.ticker = :ticker"
            params["ticker"] = ticker
        if fiscal_year is not None:
            query += " AND k.fiscal_year = :fiscal_year"
            params["fiscal_year"] = fiscal_year
        query += " ORDER BY k.ticker, k.fiscal_year, k.metric_name"

        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).fetchall()
        return [dict(zip(rows.keys(), row)) for row in rows]

    def compare_kpis(self, tickers: list[str], metric_name: str | None = None, fiscal_year: int | None = None) -> list[dict[str, Any]]:
        if not tickers:
            return []
        query = (
            "SELECT k.ticker, k.fiscal_year, k.metric_name, k.value, k.unit, k.period, "
            "k.source_page, k.confidence, k.currency, k.derived, k.value_display, k.scale, k.citations_json, k.updated_at "
            "FROM kpis k "
            "WHERE k.ticker IN (" + ",".join([f":t{i}" for i in range(len(tickers))]) + ")"
        )
        params: dict[str, Any] = {f"t{i}": t for i, t in enumerate(tickers)}
        if metric_name:
            query += " AND k.metric_name = :metric"
            params["metric"] = metric_name
        if fiscal_year is not None:
            query += " AND k.fiscal_year = :fiscal_year"
            params["fiscal_year"] = fiscal_year
        query += " ORDER BY k.ticker, k.fiscal_year, k.metric_name"

        with self._engine.connect() as conn:
            rows = conn.execute(text(query), params).fetchall()
        return [dict(zip(rows.keys(), row)) for row in rows]

    def list_filings(self) -> list[dict[str, Any]]:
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
