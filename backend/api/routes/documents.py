"""Document endpoints: list and ingest filings through the full pipeline."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException, Depends

from api.schemas import IngestRequest, IngestResponse, KPI as KPIModel
from api.schemas import Document
from chunking.semantic_chunker import SemanticChunker
from api.deps import get_db, get_pinecone_store, get_llm_client, get_embedder
from extraction.kpi_extractor import KPIExtractor
from ingestion.pdf_to_markdown import pdf_to_markdown
from backend.database.azure_sql import AzureSQL
from backend.llm.ollama_llm import OllamaLLMClient
from backend.vectorstore.ollama_embeddings import OllamaEmbedder
from backend.vectorstore.pinecone_store import PineconeStore
from backend.rag.rag_pipeline import RAGPipeline

router = APIRouter(prefix="/documents", tags=["documents"])


@router.get("", response_model=list[Document])
def list_documents(
    db: AzureSQL = Depends(get_db)
) -> list[dict]:
    return db.list_documents()


@router.post("/ingest", response_model=IngestResponse)
def ingest(
    request: IngestRequest,
    db: AzureSQL = Depends(get_db),
    chunker: SemanticChunker = Depends(),
    extractor: KPIExtractor = Depends(),
    pinecone_store: PineconeStore = Depends(get_pinecone_store),
    llm_client: OllamaLLMClient = Depends(get_llm_client),
    embedder: OllamaEmbedder = Depends(get_embedder),
) -> IngestResponse:
    source = Path(request.source_path)
    if not source.is_file():
        raise HTTPException(status_code=404, detail=f"Source PDF not found: {request.source_path}")

    markdown_path = pdf_to_markdown(source, Path("data/markdown") / f"{source.stem}.md")
    text_content = markdown_path.read_text(encoding="utf-8")

    metadata = {"ticker": request.ticker, "document": source.stem}
    chunks = chunker.chunk(text_content, metadata)

    pipeline = RAGPipeline(
        store=pinecone_store,
        chunker=chunker,
        llm=llm_client,
        embedder=embedder,
    )
    vectors = pipeline.embed_chunks(chunks)
    pinecone_store.upsert(vectors, chunks, namespace=request.ticker)

    # API contract: KPIModel.value is a required float, so KPIs without a
    # value (missing metrics) are filtered out before the response + DB write.
    # This ensures clean Pydantic responses with valid float values.
    kpis = [k for k in extractor.extract(text_content, ticker=request.ticker) if k.value is not None]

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
