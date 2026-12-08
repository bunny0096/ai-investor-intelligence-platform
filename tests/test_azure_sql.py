import pytest
import os
import json
from unittest.mock import MagicMock, patch
from backend.database.azure_sql import AzureSQL
from backend.database.ingest_kpis_sql import ingest_json_files, IngestSummary
from pathlib import Path

# --- AzureSQL Tests ---

def test_azure_sql_connection_missing_env():
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(RuntimeError, match="AZURE_SQL_SERVER must be set"):
            AzureSQL()

def test_azure_sql_schema_idempotent():
    mock_engine = MagicMock()
    db = AzureSQL(engine=mock_engine)
    db.ensure_schema()
    # Verify ensure_schema calls multiple statements
    assert mock_engine.begin.called

def test_upsert_kpis_mock():
    mock_engine = MagicMock()
    db = AzureSQL(engine=mock_engine)
    
    kpis = [{
        "ticker": "TSLA",
        "fiscal_year": 2024,
        "metric_name": "Revenue",
        "value": 1000000000.0,
        "unit": "USD",
        "period": "FY2024",
        "citations": []
    }]
    
    db.upsert_kpis(kpis)
    assert mock_engine.begin.called

# --- CLI Tests ---

def test_ingest_kpis_json_dry_run(tmp_path):
    # Setup test file
    data_dir = tmp_path / "extracted_kpis"
    data_dir.mkdir()
    test_json = data_dir / "TSLA_2024_kpis.json"
    test_json.write_text(json.dumps({
        "ticker": "TSLA",
        "fiscal_year": 2024,
        "kpis": [{
            "metric_name": "Revenue",
            "value": 1000000000.0,
            "citations": []
        }]
    }))

    summary = ingest_json_files(input_dir=data_dir, dry_run=True)
    assert summary.files == 1
    assert summary.rows_upserted == 1

def test_enrich_kpi_record():
    from backend.database.ingest_kpis_sql import enrich_kpi_record
    
    top_level = {"ticker": "AAPL", "fiscal_year": 2024}
    kpi = {"metric_name": "Revenue", "value": 100.0, "citations": []}
    
    enriched = enrich_kpi_record(kpi, top_level)
    assert enriched["ticker"] == "AAPL"
    assert enriched["fiscal_year"] == 2024
    assert enriched["currency"] == "USD"
    assert enriched["citations_json"] == "[]"
