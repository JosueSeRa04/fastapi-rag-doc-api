from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from app import db, rag
from app.main import app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    db_file = tmp_path / "test_rag.db"
    monkeypatch.setenv("RAG_DB_PATH", str(db_file))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    db.init_db(str(db_file))
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chunk_text_overlap_and_validation() -> None:
    text = "word " * 120
    chunks = rag.chunk_text(text, chunk_size=100, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 100 for c in chunks)

    with pytest.raises(ValueError):
        rag.chunk_text(text, chunk_size=100, overlap=100)


def test_cosine_similarity_bounds() -> None:
    v1 = rag.local_hash_embed("fastapi python sql rest api")
    v2 = rag.local_hash_embed("fastapi python sql rest api")
    assert round(rag.cosine_similarity(v1, v2), 6) == 1.0
    assert rag.cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_ingest_and_list_documents(client: TestClient) -> None:
    payload = {
        "filename": "claims_policy.txt",
        "content": (
            "Auto insurance claim validation requires checking the policy number, "
            "incident date, vehicle VIN, and OCR-extracted invoice fields before payout."
        ),
        "chunk_size": 100,
        "overlap": 20,
    }
    res = client.post("/documents", json=payload)
    assert res.status_code == 201
    body = res.json()
    assert body["document_id"] >= 1
    assert body["chunk_count"] >= 2

    list_res = client.get("/documents")
    assert list_res.status_code == 200
    docs = list_res.json()
    assert len(docs) == 1
    assert docs[0]["filename"] == "claims_policy.txt"
    assert docs[0]["chunk_count"] == body["chunk_count"]


def test_ingest_rejects_invalid_input(client: TestClient) -> None:
    res = client.post("/documents", json={"filename": "empty.txt", "content": "   "})
    assert res.status_code == 422

    res_bad_overlap = client.post(
        "/documents",
        json={
            "filename": "bad.txt",
            "content": "Valid length document text for testing overlap bounds.",
            "chunk_size": 80,
            "overlap": 80,
        },
    )
    assert res_bad_overlap.status_code == 422


def test_query_returns_grounded_sources(client: TestClient) -> None:
    client.post(
        "/documents",
        json={
            "filename": "ocr_guide.txt",
            "content": (
                "Mistral OCR and Azure Content Understanding extract structured JSON fields "
                "from bank request forms to reduce manual verification effort."
            ),
        },
    )
    res = client.post(
        "/query",
        json={"question": "Which tools extract structured JSON fields from bank forms?", "top_k": 2},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["grounded"] is True
    assert data["mode"] == "local_extractive"
    assert len(data["sources"]) >= 1
    assert data["sources"][0]["filename"] == "ocr_guide.txt"
    assert data["sources"][0]["score"] > 0.15


def test_query_ungrounded_fallback_and_delete_404(client: TestClient) -> None:
    client.post(
        "/documents",
        json={
            "filename": "refunds.txt",
            "content": "Refunds are processed within five business days after ticket approval.",
        },
    )
    res = client.post(
        "/query",
        json={"question": "quantum entanglement photosynthesis zebra", "min_score": 0.25},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["grounded"] is False
    assert data["mode"] == "ungrounded_fallback"
    assert data["sources"] == []

    del_missing = client.delete("/documents/9999")
    assert del_missing.status_code == 404
