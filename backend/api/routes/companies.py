"""Companies endpoint: list ingested companies from Azure SQL."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.schemas import Company
from api.deps import get_db
from backend.database.azure_sql import AzureSQL

router = APIRouter(prefix="/companies", tags=["companies"])


@router.get("", response_model=list[Company])
def list_companies(
    db: AzureSQL = Depends(get_db)
) -> list[Company]:
    """List all tracked companies from Azure SQL."""
    # Use raw SQL to get companies (AzureSQL doesn't have a dedicated method yet)
    with db._engine.connect() as conn:
        rows = conn.execute(
            """
            SELECT company_id, ticker, name, sector, updated_at
            FROM companies
            ORDER BY ticker
            """
        ).fetchall()

    return [
        Company(
            company_id=row[0],
            ticker=row[1],
            name=row[2],
            sector=row[3],
            updated_at=row[4],
        )
        for row in rows
    ]