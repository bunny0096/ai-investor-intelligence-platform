"""Research endpoint: RAG questions over the filing corpus."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from api.schemas import CitedChunk, ResearchQuery, ResearchResponse
from api.deps import get_llm_client, get_embedder, get_pinecone_store, get_health_status
from backend.llm.ollama_llm import OllamaLLMClient
from backend.vectorstore.ollama_embeddings import OllamaEmbedder
from backend.vectorstore.pinecone_store import PineconeStore
from backend.rag.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/research", tags=["research"])


@router.post("", response_model=ResearchResponse)
def research(
    request: ResearchQuery,
    llm_client: OllamaLLMClient = Depends(get_llm_client),
    embedder: OllamaEmbedder = Depends(get_embedder),
    pinecone_store: PineconeStore = Depends(get_pinecone_store),
    health_status: dict = Depends(get_health_status)
) -> ResearchResponse:
    """Answer research questions using RAG pipeline."""
    # Check if services are available
    if health_status.get("ollama") != "ok":
        raise HTTPException(status_code=503, detail="Ollama service is not available")
    if health_status.get("pinecone") not in ("ok", "not-configured"):
        raise HTTPException(status_code=503, detail="Pinecone service is not available")

    try:
        rag_pipeline = RAGPipeline(
            llm=llm_client,
            embedder=embedder,
            store=pinecone_store,
        )
        answer = rag_pipeline.answer(
            question=request.question,
            top_k=request.top_k,
            ticker=request.tickers[0] if request.tickers else None,
            fiscal_year=request.fiscal_year if 'fiscal_year' in request else None
        )
        return ResearchResponse(
            answer=answer.text,
            citations=[
                CitedChunk(text=c.text, source=c.source, score=c.score)
                for c in answer.citations
            ],
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Research query failed: {str(e)}"
        )
