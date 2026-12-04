import hashlib
import math
import os
import re
from typing import Any

import httpx

VECTOR_DIM = 256
TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9áéíóúñÁÉÍÓÚÑ]+")


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping character windows while trimming whitespace."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size")

    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    step = chunk_size - overlap
    start = 0
    while start < len(cleaned):
        end = start + chunk_size
        chunks.append(cleaned[start:end].strip())
        if end >= len(cleaned):
            break
        start += step
    return chunks


def local_hash_embed(text: str, dim: int = VECTOR_DIM) -> list[float]:
    """Deterministic L2-normalized bag-of-tokens embedding for local/offline mode."""
    vec = [0.0] * dim
    tokens = TOKEN_PATTERN.findall(text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % dim
        vec[bucket] += 1.0

    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve_top_k(
    query_vec: list[float],
    chunks: list[dict[str, Any]],
    top_k: int = 3,
    min_score: float = 0.15,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for chunk in chunks:
        score = cosine_similarity(query_vec, chunk["embedding"])
        if score >= min_score:
            scored.append(
                {
                    "document_id": chunk["document_id"],
                    "filename": chunk["filename"],
                    "chunk_index": chunk["chunk_index"],
                    "content": chunk["content"],
                    "score": round(score, 4),
                }
            )
    scored.sort(key=lambda item: item["score"], reverse=True)
    return scored[:top_k]


async def generate_grounded_answer(
    question: str,
    sources: list[dict[str, Any]],
) -> tuple[str, str]:
    """Return (answer, mode). Uses OpenAI API if OPENAI_API_KEY is set, else extractive fallback."""
    if not sources:
        return (
            "Insufficient context in the indexed documents to answer this question reliably.",
            "ungrounded_fallback",
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        top_snippets = " ".join(s["content"] for s in sources[:2])
        return (
            f"Based on {sources[0]['filename']} (score {sources[0]['score']}): {top_snippets}",
            "local_extractive",
        )

    context_block = "\n\n".join(
        f"[{s['filename']}#chunk-{s['chunk_index']}]\n{s['content']}" for s in sources
    )
    payload = {
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "temperature": 0.1,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Answer strictly using the provided context. If the answer is not in the "
                    "context, reply that there is insufficient information. Cite filenames."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {question}",
            },
        ],
    }

    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"].strip(), "openai_llm"
    except (httpx.HTTPError, KeyError, IndexError):
        # Graceful degradation if external LLM API times out or fails
        return (
            f"LLM unavailable; top grounded excerpt from {sources[0]['filename']}: "
            f"{sources[0]['content']}",
            "fallback_after_llm_error",
        )
