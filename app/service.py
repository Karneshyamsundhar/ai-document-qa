"""The RAG pipeline: ingest documents, then retrieve and answer with citations."""

import re
from dataclasses import dataclass

from app.config import Settings
from app.ingestion import chunk_pages, extract_pages
from app.providers import NO_ANSWER, AnswerGenerator, Embedder
from app.vector_store import DocumentRecord, SearchHit, VectorStore


@dataclass(frozen=True)
class Citation:
    number: int
    hit: SearchHit


@dataclass(frozen=True)
class Answer:
    text: str
    citations: list[Citation]


class DocumentQAService:
    def __init__(
        self,
        settings: Settings,
        store: VectorStore,
        embedder: Embedder,
        generator: AnswerGenerator,
    ):
        self._settings = settings
        self._store = store
        self._embedder = embedder
        self._generator = generator

    def ingest(self, filename: str, data: bytes) -> DocumentRecord:
        pages = extract_pages(data, self._settings.max_pages)
        chunks = chunk_pages(pages, self._settings.chunk_size, self._settings.chunk_overlap)
        embeddings = self._embedder.embed([chunk.text for chunk in chunks])
        return self._store.add_document(
            filename, len(pages), chunks, embeddings, self._embedder.name
        )

    def list_documents(self) -> list[DocumentRecord]:
        return self._store.list_documents()

    def delete_document(self, document_id: str) -> bool:
        return self._store.delete_document(document_id)

    def ask(self, question: str, document_ids: list[str] | None = None) -> Answer:
        query = self._embedder.embed([question])[0]
        hits = self._store.search(
            query,
            self._embedder.name,
            self._settings.top_k,
            self._settings.min_score,
            document_ids,
        )
        if not hits:
            # Nothing relevant: skip the LLM so it has no chance to invent an answer.
            return Answer(NO_ANSWER, [])
        text = self._generator.answer(question, [hit.text for hit in hits])
        return Answer(text, _citations_used(text, hits))


def _citations_used(text: str, hits: list[SearchHit]) -> list[Citation]:
    """Return only the sources the answer cites, ignoring numbers that do not exist."""
    numbers = {
        int(number)
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
        for number in group.split(",")
    }
    return [Citation(n, hits[n - 1]) for n in sorted(numbers) if 1 <= n <= len(hits)]
