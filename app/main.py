from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from app import db, rag


def get_db_path() -> str:
    return os.getenv("RAG_DB_PATH", db.DEFAULT_DB_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db(get_db_path())
    yield


app = FastAPI(
    title="FastAPI RAG Document API",
    version="1.0.0",
    description="Lightweight REST API for document ingestion, chunking, vector retrieval, and grounded Q&A.",
    lifespan=lifespan,
)


class IngestRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200, examples=["policy_v1.txt"])
    content: str = Field(..., min_length=10, description="Plain text extracted from a document or OCR step.")
    chunk_size: int = Field(default=400, ge=50, le=2000)
    overlap: int = Field(default=80, ge=0, le=500)


class IngestResponse(BaseModel):
    document_id: int
    filename: str
    chunk_count: int


class DocumentSummary(BaseModel):
    id: int
    filename: str
    created_at: str
    chunk_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=10)
    min_score: float = Field(default=0.15, ge=0.0, le=1.0)


class SourceChunk(BaseModel):
    document_id: int
    filename: str
    chunk_index: int
    content: str
    score: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    mode: str
    grounded: bool
    sources: list[SourceChunk]


@app.get("/health")
def health() -> dict[str, str]:
    db.init_db(get_db_path())
    return {"status": "ok"}


@app.post("/documents", response_model=IngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_document(payload: IngestRequest) -> IngestResponse:
    if payload.overlap >= payload.chunk_size:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="overlap must be strictly less than chunk_size",
        )

    chunks = rag.chunk_text(
        payload.content,
        chunk_size=payload.chunk_size,
        overlap=payload.overlap,
    )
    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="content cannot be blank",
        )

    chunks_with_vecs = [(chunk, rag.local_hash_embed(chunk)) for chunk in chunks]
    doc_id = db.insert_document_with_chunks(
        filename=payload.filename,
        raw_text=payload.content,
        chunks_with_embeddings=chunks_with_vecs,
        db_path=get_db_path(),
    )
    return IngestResponse(
        document_id=doc_id,
        filename=payload.filename,
        chunk_count=len(chunks),
    )


@app.get("/documents", response_model=list[DocumentSummary])
def list_documents() -> list[DocumentSummary]:
    rows = db.list_documents(db_path=get_db_path())
    return [DocumentSummary(**row) for row in rows]


@app.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(doc_id: int) -> None:
    deleted = db.delete_document(doc_id, db_path=get_db_path())
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document {doc_id} not found",
        )


@app.post("/query", response_model=QueryResponse)
async def query_documents(payload: QueryRequest) -> QueryResponse:
    all_chunks = db.fetch_all_chunks(db_path=get_db_path())
    query_vec = rag.local_hash_embed(payload.question)
    sources = rag.retrieve_top_k(
        query_vec=query_vec,
        chunks=all_chunks,
        top_k=payload.top_k,
        min_score=payload.min_score,
    )
    answer, mode = await rag.generate_grounded_answer(payload.question, sources)
    return QueryResponse(
        question=payload.question,
        answer=answer,
        mode=mode,
        grounded=len(sources) > 0,
        sources=[SourceChunk(**src) for src in sources],
    )
