from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
import sqlite3
from typing import Any, Iterator

DEFAULT_DB_PATH = os.getenv("RAG_DB_PATH", "rag_docs.db")


@contextmanager
def get_connection(db_path: str = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                raw_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding_json TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
            """
        )


def insert_document_with_chunks(
    filename: str,
    raw_text: str,
    chunks_with_embeddings: list[tuple[str, list[float]]],
    db_path: str = DEFAULT_DB_PATH,
) -> int:
    created_at = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO documents (filename, raw_text, created_at) VALUES (?, ?, ?)",
            (filename, raw_text, created_at),
        )
        doc_id = int(cur.lastrowid)
        conn.executemany(
            """
            INSERT INTO chunks (document_id, chunk_index, content, embedding_json)
            VALUES (?, ?, ?, ?)
            """,
            [
                (doc_id, idx, text, json.dumps(vec))
                for idx, (text, vec) in enumerate(chunks_with_embeddings)
            ],
        )
        return doc_id


def list_documents(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT d.id, d.filename, d.created_at, COUNT(c.id) AS chunk_count
            FROM documents d
            LEFT JOIN chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]


def delete_document(doc_id: int, db_path: str = DEFAULT_DB_PATH) -> bool:
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        return cur.rowcount > 0


def fetch_all_chunks(db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.document_id, d.filename, c.chunk_index, c.content, c.embedding_json
            FROM chunks c
            INNER JOIN documents d ON d.id = c.document_id
            """
        ).fetchall()
        result: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["embedding"] = json.loads(item.pop("embedding_json"))
            result.append(item)
        return result
