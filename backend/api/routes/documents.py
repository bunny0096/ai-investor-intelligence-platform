"""Document endpoints: list and ingest filings through the full pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.schemas import IngestRequest, IngestResponse, KPI as KPIModel
from api.schemas import Document
from chunking.semantic_chunker import SemanticChunker
from database.azure_sql import AzureSQL
from extraction.kpi_extractor import KPIExtractor
from ingestion.pdf_to_markdown import pdf_to_markdown
from rag.rag_pipeline import RAGPipeline
from vectorstore.pinecone_store import PineconeStore

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=list[Document])
def list_documents() -> list[dict]:
    return _db().list_documents()


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    source = Path(request.source_path)
    if not source.is_file():
        raise HTTPException(status_code=404, detail=f"Source PDF not found: {request.source_path}")

    markdown_path = pdf_to_markdown(source, Path("data/markdown") / f"{source.stem}.md")
    text_content = markdown_path.read_text(encoding="utf-8")

    chunker = SemanticChunker()
    metadata = {"ticker": request.ticker, "document": source.stem}
    chunks = chunker.chunk(text_content, metadata)

    pipeline = RAGPipeline(store=PineconeStore(), chunker=chunker)
    vectors = pipeline.embed_chunks(chunks)
    PineconeStore().upsert(vectors, chunks, namespace=request.ticker)

    extractor = KPIExtractor()
    # API contract: KPIModel.value is a required float, so KPIs without a
    # value (missing metrics) are filtered out before the response + DB write.
    kpis = [k for k in extractor.extract(text_content, ticker=request.ticker) if k.value is not None]

    db = _db()
    company_id = db.upsert_company(request.ticker, request.name, request.sector)
    document_id = db.upsert_document(
        company_id=company_id,
        ticker=request.ticker,
        filing_type=request.filing_type,
        period_end=request.period_end,
        source_path=str(source),
    )
    db.insert_kpis(
        document_id,
        company_id,
        [k.to_dict() for k in kpis],
    )

    document = db.list_documents()[0]
    return IngestResponse(
        document=Document(
            document_id=document.get("document_id", document_id),
            company_id=company_id,
            ticker=request.ticker,
            filing_type=request.filing_type,
            period_end=request.period_end,
            source_path=str(source),
        ),
        chunks=len(chunks),
        kpis=[
            KPIModel(
                metric_name=k.metric_name,
                value=k.value,
                unit=k.unit,
                period=k.period,
                confidence=k.confidence,
            )
            for k in kpis
        ],
    )


def _db() -> AzureSQL:
    return AzureSQL()
