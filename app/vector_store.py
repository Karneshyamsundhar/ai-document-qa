"""A small persistent vector store: SQLite for storage, NumPy for similarity search.

Search is exact (brute force), O(n * d). That is fast enough for tens of thousands of
chunks and needs no extra infrastructure. For millions, swap in pgvector or FAISS.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from app.ingestion import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id         TEXT PRIMARY KEY,
    filename   TEXT NOT NULL,
    pages      INTEGER NOT NULL,
    embedder   TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        INTEGER NOT NULL,
    text        TEXT NOT NULL,
    embedding   BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_chunks_document ON chunks(document_id);
"""


@dataclass(frozen=True)
class DocumentRecord:
    id: str
    filename: str
    pages: int
    chunks: int
    created_at: str


@dataclass(frozen=True)
class SearchHit:
    document_id: str
    filename: str
    page: int
    text: str
    score: float


class VectorStore:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._path = path
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # One connection per operation: FastAPI runs sync endpoints on a thread pool.
        db = sqlite3.connect(self._path, timeout=10)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:  # commit on success, roll back on error
                yield db
        finally:
            db.close()

    def add_document(
        self,
        filename: str,
        pages: int,
        chunks: list[Chunk],
        embeddings: np.ndarray,
        embedder: str,
    ) -> DocumentRecord:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        record = DocumentRecord(
            id=uuid4().hex,
            filename=filename,
            pages=pages,
            chunks=len(chunks),
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        with self._connect() as db:
            db.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (record.id, filename, pages, embedder, record.created_at),
            )
            db.executemany(
                "INSERT INTO chunks (document_id, page, text, embedding) VALUES (?, ?, ?, ?)",
                [
                    (record.id, chunk.page, chunk.text, vector.astype(np.float32).tobytes())
                    for chunk, vector in zip(chunks, embeddings, strict=True)
                ],
            )
        return record

    def list_documents(self) -> list[DocumentRecord]:
        with self._connect() as db:
            rows = db.execute(
                """SELECT d.id, d.filename, d.pages, d.created_at, COUNT(c.id) AS chunks
                   FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
                   GROUP BY d.id ORDER BY d.created_at DESC, d.rowid DESC"""
            ).fetchall()
        return [DocumentRecord(**dict(row)) for row in rows]

    def delete_document(self, document_id: str) -> bool:
        with self._connect() as db:
            return db.execute("DELETE FROM documents WHERE id = ?", (document_id,)).rowcount > 0

    def search(
        self,
        query: np.ndarray,
        embedder: str,
        top_k: int,
        min_score: float,
        document_ids: list[str] | None = None,
    ) -> list[SearchHit]:
        """Return the chunks most similar to `query`, best first.

        Only documents embedded with the same model are searched, because vectors from
        different models are not comparable.
        """
        sql = """SELECT c.document_id, d.filename, c.page, c.text, c.embedding
                 FROM chunks c JOIN documents d ON d.id = c.document_id
                 WHERE d.embedder = ?"""
        parameters: list[str] = [embedder]
        if document_ids is not None:
            if not document_ids:
                return []
            sql += f" AND d.id IN ({','.join('?' * len(document_ids))})"
            parameters.extend(document_ids)

        with self._connect() as db:
            rows = db.execute(sql, parameters).fetchall()
        if not rows:
            return []

        matrix = np.frombuffer(b"".join(row["embedding"] for row in rows), dtype=np.float32)
        # Rows and query are unit vectors, so the dot product is the cosine similarity.
        scores = matrix.reshape(len(rows), -1) @ query
        best = np.argsort(-scores, kind="stable")[:top_k]
        return [
            SearchHit(
                document_id=rows[i]["document_id"],
                filename=rows[i]["filename"],
                page=rows[i]["page"],
                text=rows[i]["text"],
                score=float(scores[i]),
            )
            for i in best
            if scores[i] >= min_score
        ]
