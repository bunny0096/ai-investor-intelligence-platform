"""API tests for the Investor Intelligence Platform FastAPI application.

This file tests all endpoints with proper dependency injection overrides using FastAPI
TestClient, avoiding import-time errors by mocking external service dependencies.
"""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.database.azure_sql import AzureSQL
from backend.llm.ollama_llm import OllamaLLMClient
from backend.vectorstore.ollama_embeddings import OllamaEmbedder
from backend.vectorstore.pinecone_store import PineconeStore
from api.main import app


class MockAzureSQL:
    """Mock AzureSQL for testing."""
    
    def summary_counts(self) -> dict:
        return {"companies": 0, "documents": 0, "kpis": 0}
    
    def get_kpis(self, ticker: str = None, fiscal_year: int = None):
        return []
    
    def list_documents(self):
        return []
    
    def list_filings(self):
        return []
    
    def upsert_company(self, ticker: str, name: str, sector: str = None):
        return 1
    
    def upsert_document(self, company_id: int, ticker: str, filing_type: str = "10-K", 
                      period_end: str = None, source_path: str = None):
        return 1
    
    def insert_kpis(self, document_id: int, company_id: int, kpis: list) -> int:
        return 0


class MockOllamaLLMClient:
    """Mock Ollama LLM client for testing."""
    
    def generate_structured(self, prompt: str, schema, system: str = None, max_tokens: int = None):
        from typing import Any
        return schema(kpis=[], citations=[], auxiliary={}, methodology={})


class MockOllamaEmbedder:
    """Mock Ollama embedder for testing."""
    
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 768 for _ in texts]
    
    def embed_query(self, query: str) -> list[float]:
        return [0.0] * 768


class MockPineconeStore:
    """Mock Pinecone store for testing."""
    
    def similarity_search(self, query: str, top_k: int = 4, **kwargs):
        return []


def setup_dependency_overrides():
    """Setup FastAPI dependency overrides for testing."""
    from api.deps import (
        get_db,
        get_pinecone_store, 
        get_llm_client,
        get_embedder,
        get_health_status,
    )
    
    # Override all dependencies with mocks
    app.dependency_overrides[get_db] = lambda: MockAzureSQL()
    app.dependency_overrides[get_pinecone_store] = lambda: MockPineconeStore()
    app.dependency_overrides[get_llm_client] = lambda: MockOllamaLLMClient()
    app.dependency_overrides[get_embedder] = lambda: MockOllamaEmbedder()
    app.dependency_overrides[get_health_status] = lambda: {
        "ollama": "ok",
        "ollama_llm": "ok", 
        "pinecone": "ok",
        "azure_sql": "ok"
    }


@pytest.fixture
def client():
    """Fixture for FastAPI test client."""
    setup_dependency_overrides()
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def cleanup_dependency_overrides():
    """Clean up dependency overrides after each test."""
    yield
    # Clear all overrides
    app.dependency_overrides.clear()


class TestAPIEndpoints:
    """Test all API endpoints with proper dependency injection."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
    
    def test_health_endpoint(self, client):
        """Test health endpoint with fast timeout checks."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "services" in data
        assert "ollama" in data["services"]
        assert "ollama_llm" in data["services"]
        assert "pinecone" in data["services"]
        assert "azure_sql" in data["services"]
    
    def test_health_endpoint_with_slash(self, client):
        """Test health endpoint with leading slash."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
    
    def test_companies_endpoint(self, client):
        """Test companies endpoint."""
        response = client.get("/api/companies")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
    
    def test_kpis_endpoint(self, client):
        """Test KPIs endpoint with optional filters."""
        # Test without filters
        response = client.get("/api/kpis")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
        
        # Test with ticker filter
        response = client.get("/api/kpis?ticker=TSLA")
        assert response.status_code == 200
        
        # Test with fiscal_year filter
        response = client.get("/api/kpis?fiscal_year=2024")
        assert response.status_code == 200
        
        # Test with metric_name filter
        response = client.get("/api/kpis?metric_name=Revenue")
        assert response.status_code == 200
    
    def test_compare_endpoint_get(self, client):
        """Test GET compare endpoint."""
        response = client.get("/api/compare?tickers=TSLA,AAPL")
        assert response.status_code == 200
        data = response.json()
        assert "rows" in data
        assert "as_of" in data
    
    def test_compare_endpoint_post(self, client):
        """Test POST compare endpoint."""
        payload = {
            "tickers": ["TSLA", "AAPL"],
            "metrics": ["Revenue", "Net Income"]
        }
        response = client.post("/api/compare", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "rows" in data
        assert "as_of" in data
    
    def test_research_endpoint(self, client):
        """Test research endpoint."""
        payload = {
            "question": "What is Tesla's revenue in 2024?",
            "top_k": 3
        }
        response = client.post("/api/research", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "citations" in data
    
    def test_dashboard_summary_endpoint(self, client):
        """Test dashboard summary endpoint."""
        response = client.get("/api/dashboard/summary")
        assert response.status_code == 200
        data = response.json()
        assert "companies" in data
        assert "documents" in data
        assert "kpis" in data
        assert "top_metrics" in data
    
    def test_documents_list_endpoint(self, client):
        """Test documents list endpoint."""
        response = client.get("/api/documents")
        assert response.status_code == 200
        data = response.json()
        assert isinstance(data, list)
    
    def test_ingest_endpoint_validation(self, client):
        """Test ingest endpoint validation (missing required fields)."""
        payload = {
            # Missing required fields: ticker, name, source_path
        }
        response = client.post("/api/documents/ingest", json=payload)
        assert response.status_code == 422  # Validation error
    
    def test_health_endpoint_with_service_unavailable(self, client):
        """Test health endpoint when services are unavailable."""
        # This should still return 200 with status "degraded" or "error"
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "services" in data
    
    def test_dependency_injection_overrides(self, client):
        """Test that dependency injection overrides work correctly."""
        # Verify that our mock dependencies are being used
        response = client.get("/api/companies")
        assert response.status_code == 200
        
        response = client.get("/api/kpis")
        assert response.status_code == 200


class TestAPIErrorHandling:
    """Test error handling in API endpoints."""
    
    def test_invalid_json(self, client):
        """Test invalid JSON handling."""
        response = client.post(
            "/api/compare",
            data="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
    
    def test_missing_tickers_in_compare(self, client):
        """Test missing tickers in compare request."""
        payload = {
            "tickers": [],
            "metrics": ["Revenue"]
        }
        response = client.post("/api/compare", json=payload)
        assert response.status_code == 422
    
    def test_invalid_metric_filters(self, client):
        """Test invalid metric filters."""
        response = client.get("/api/kpis?metric_name=")
        assert response.status_code == 200  # Should not error, just return empty results


class TestServiceUnavailable:
    """Test behavior when services are unavailable."""
    
    def setup_method(self):
        """Setup before each test."""
        self.original_overrides = app.dependency_overrides.copy()
        
        # Override health status to show unavailable services
        from api.deps import get_health_status
        app.dependency_overrides[get_health_status] = lambda: {
            "ollama": "error",
            "ollama_llm": "error", 
            "pinecone": "not-configured",
            "azure_sql": "not-configured"
        }
    
    def teardown_method(self):
        """Cleanup after each test."""
        app.dependency_overrides.clear()
        app.dependency_overrides.update(self.original_overrides)
    
    def test_health_endpoint_with_unavailable_services(self, client):
        """Test health endpoint when services are unavailable."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["error", "degraded", "not-configured"]


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])