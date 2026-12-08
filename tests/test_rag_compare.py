import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock

from backend.api.main import app
from backend.database.azure_sql import AzureSQL
from backend.llm.ollama_llm import OllamaLLMClient
from backend.vectorstore.pinecone_store import PineconeStore
from backend.vectorstore.ollama_embeddings import OllamaEmbedder

# Mock dependencies
mock_db = MagicMock(spec=AzureSQL)
mock_pinecone = MagicMock(spec=PineconeStore)
mock_embedder = MagicMock(spec=OllamaEmbedder)
mock_llm = MagicMock(spec=OllamaLLMClient)

def override_dependencies():
    from api.deps import get_db, get_pinecone_store, get_embedder, get_llm_client, get_rag_pipeline
    app.dependency_overrides[get_db] = lambda: mock_db
    app.dependency_overrides[get_pinecone_store] = lambda: mock_pinecone
    app.dependency_overrides[get_embedder] = lambda: mock_embedder
    app.dependency_overrides[get_llm_client] = lambda: mock_llm
    app.dependency_overrides[get_rag_pipeline] = lambda: RAGPipeline(
        store=mock_pinecone,
        embedder=mock_embedder,
        llm=mock_llm,
        db=mock_db
    )

@pytest.fixture(autouse=True)
def setup_and_teardown():
    override_dependencies()
    yield
    app.dependency_overrides.clear()

client = TestClient(app)

def test_rag_endpoint_with_citations():
    # Mock Pinecone retrieval and LLM response
    mock_pinecone.query.return_value = [MagicMock(text="Mock chunk", metadata={"ticker": "TSLA", "fiscal_year": 2024, "section": "Revenue", "page_number": 1})]
    mock_llm.complete.return_value = "Answer with citations."
    response = client.post(
        "/api/research",
        json={"question": "What is TSLA's revenue in 2024?", "tickers": ["TSLA"], "fiscal_year": 2024}
    )
    assert response.status_code == 200
    data = response.json()
    assert "citations" in data
    assert "TSLA" in data["citations"][0]["text"]

def test_compare_endpoint_summary():
    # Mock AzureSQL KPI retrieval
    mock_db.get_kpis.return_value = [{"metric_name": "Revenue", "value": 1000000, "unit": "USD"}]
    # Mock LLM summary generation
    mock_llm.complete.return_value = "Comparative summary."
    response = client.post(
        "/api/compare",
        json={"tickers": ["TSLA", "AAPL"], "metrics": ["Revenue"]}
    )
    assert response.status_code == 200
    data = response.json()
    assert "summary" in data
    assert data["summary"] == "Comparative summary."

def test_rag_endpoint_empty_context():
    mock_pinecone.query.return_value = []
    response = client.post(
        "/api/research",
        json={"question": "Invalid question"}
    )
    assert response.status_code == 200
    assert "No relevant context found" in response.json()["answer"]

def test_compare_endpoint_no_kpis():
    mock_db.get_kpis.return_value = []
    response = client.post(
        "/api/compare",
        json={"tickers": ["TSLA"], "metrics": ["Revenue"]}
    )
    assert response.status_code == 200
    assert response.json()["summary"] == ""
