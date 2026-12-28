from types import SimpleNamespace

import numpy as np
import pytest

from app.ingestion import Chunk, chunk_pages
from app.providers import HashingEmbedder, OpenAIAnswerGenerator, OpenAIEmbedder
from app.service import DocumentQAService
from app.vector_store import VectorStore


def test_chunks_respect_size_and_keep_page_numbers():
    pages = ["One sentence here. " * 40, "", "Short page."]
    chunks = chunk_pages(pages, size=200, overlap=40)
    assert all(len(c.text) <= 200 for c in chunks)
    assert {c.page for c in chunks} == {1, 3}


def test_chunking_loses_no_words():
    words = [f"word{i}" for i in range(500)]
    chunks = chunk_pages([" ".join(words)], size=120, overlap=30)
    assert {w for c in chunks for w in c.text.split()} == set(words)


def test_chunking_handles_text_without_spaces():
    chunks = chunk_pages(["x" * 1000], size=100, overlap=20)
    assert chunks and all(len(c.text) <= 100 for c in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_pages(["text"], size=10, overlap=10)


def test_hashing_embeddings_are_unit_length_and_deterministic():
    embedder = HashingEmbedder()
    first, second = embedder.embed(["annual leave policy"]), embedder.embed(["annual leave policy"])
    assert np.allclose(np.linalg.norm(first, axis=1), 1)
    assert np.array_equal(first, second)


def test_search_ranks_by_similarity_and_ignores_other_embedders(tmp_path):
    store = VectorStore(str(tmp_path / "s.db"))
    vectors = np.eye(3, dtype=np.float32)
    store.add_document("a.pdf", 1, [Chunk(1, t) for t in "xyz"], vectors, "model-a")
    store.add_document("b.pdf", 1, [Chunk(1, "other")], np.ones((1, 5)), "model-b")
    query = np.array([0.6, 0.8, 0.0], dtype=np.float32)
    hits = store.search(query, "model-a", top_k=5, min_score=0.1)
    assert [h.text for h in hits] == ["y", "x"]


def test_only_cited_sources_are_returned(settings, handbook):
    class FakeLLM:
        def answer(self, question, sources):
            return "24 days [1]. Made-up source [9]."

    service = DocumentQAService(
        settings, VectorStore(settings.database_path), HashingEmbedder(), FakeLLM()
    )
    service.ingest("handbook.pdf", handbook)
    answer = service.ask("How many days of annual leave?")
    assert [c.number for c in answer.citations] == [1]


def test_openai_providers_build_the_expected_requests():
    calls = []

    def create_embeddings(model, input):
        calls.append(len(input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in input])

    def create_chat(**kwargs):
        calls.append(kwargs["messages"][1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Yes [1]"))]
        )

    client = SimpleNamespace(
        embeddings=SimpleNamespace(create=create_embeddings),
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_chat)),
    )
    vectors = OpenAIEmbedder(client, "m").embed(["t"] * 150)
    assert vectors.shape == (150, 2)
    assert np.allclose(vectors[0], [0.6, 0.8])
    assert OpenAIAnswerGenerator(client, "m").answer("Q?", ["alpha", "beta"]) == "Yes [1]"
    assert calls[:2] == [100, 50]
    assert "[1] alpha" in calls[2] and "[2] beta" in calls[2]
