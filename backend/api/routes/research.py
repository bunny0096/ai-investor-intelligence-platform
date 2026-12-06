"""Research endpoint: RAG questions over the filing corpus."""

from __future__ import annotations

from fastapi import APIRouter

from api.schemas import CitedChunk, ResearchQuery, ResearchResponse
from rag.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/research", tags=["research"])


@router.post("", response_model=ResearchResponse)
def research(request: ResearchQuery) -> ResearchResponse:
    pipeline = RAGPipeline()
    answer = pipeline.answer(
        question=request.question,
        top_k=request.top_k,
        ticker=request.tickers[0] if request.tickers else None,
    )
    return ResearchResponse(
        answer=answer.text,
        citations=[
            CitedChunk(text=c.text, source=c.source, score=c.score)
            for c in answer.citations
        ],
    )
