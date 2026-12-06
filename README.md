# FastAPI RAG Document API

A clean, lightweight Python REST API for ingesting text/OCR documents, splitting them into overlapping chunks, storing them in SQLite, and answering questions with grounded retrieval (`top_k` cosine similarity + minimum relevance threshold to prevent hallucinations).

Runs **100% locally out of the box** (no API keys required for local testing) and optionally connects to the OpenAI Chat Completions API via `httpx` with explicit timeouts and graceful fallback.

---

## Architecture

```text
POST /documents ──► Pydantic Validation ──► Sliding-Window Chunker ──► Embeddings ──► SQLite (documents + chunks)
                                                                                                │
POST /query     ──► Query Embedding ──► Cosine Similarity (top_k >= min_score) ◄────────────────┘
                                                │
                                                ▼
                                Grounded Answer (OpenAI API w/ timeout OR local extractive fallback)
                                + Explicit "Insufficient context" response when no chunk meets threshold
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Service and SQLite connectivity check |
| `POST` | `/documents` | Ingest a document, chunk with overlap, embed, and persist (`201 Created`) |
| `GET` | `/documents` | List stored documents with `chunk_count` (`LEFT JOIN ... GROUP BY`) |
| `DELETE` | `/documents/{doc_id}` | Delete a document and cascade-delete its chunks (`204` or `404`) |
| `POST` | `/query` | Retrieve top-k chunks above `min_score` and return a grounded answer with citations |

## Quickstart

### Local (Python)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### Docker

```bash
docker compose up --build
```

Interactive Swagger docs will be available at `http://127.0.0.1:8000/docs`.

> **Portfolio note:** Because my production work in banking and B2B SaaS lives in private repositories under NDA, this public repo is a clean, self-contained reference implementation demonstrating how I structure FastAPI services, parameterized SQLite/SQL storage, RAG retrieval, grounding safeguards, Docker packaging, and automated `pytest` tests.

### Example Requests

```bash
# 1. Ingest a document
curl -X POST http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"filename":"ocr_guide.txt","content":"Mistral OCR and Azure Content Understanding extract structured JSON fields from bank request forms to reduce manual verification effort."}'

# 2. Query with grounding
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question":"Which tools extract structured JSON fields?","top_k":3,"min_score":0.15}'
```

## Running Tests

```bash
pytest -v
```

## Engineering Decisions

- **Parameterized SQL (`?`):** Prevents SQL injection and keeps storage simple with normalized `documents` / `chunks` tables and `ON DELETE CASCADE`.
- **Anti-hallucination threshold (`min_score`):** If no retrieved chunk clears the similarity threshold, the endpoint explicitly returns `grounded: false` instead of fabricating an answer.
- **Resilient external LLM calls:** Uses `httpx.AsyncClient(timeout=10.0)` and degrades cleanly to extractive citations if the upstream LLM API fails or times out.
- **Deterministic testability:** Tests run in milliseconds against an isolated temporary SQLite database (`tmp_path`) with zero external network calls.
