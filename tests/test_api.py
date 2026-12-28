from fastapi.testclient import TestClient
from openai import OpenAIError

from app.main import create_app
from app.providers import NO_ANSWER
from tests.conftest import make_pdf


def upload(client, data: bytes, name: str = "handbook.pdf"):
    return client.post("/documents", files={"file": (name, data, "application/pdf")})


def test_health_reports_mode(client):
    assert client.get("/health").json() == {"status": "ok", "mode": "offline"}


def test_index_page_is_served(client):
    assert "AI Document Q&amp;A" in client.get("/").text


def test_upload_returns_metadata_and_lists_document(client, handbook):
    response = upload(client, handbook)
    assert response.status_code == 201
    assert response.json()["pages"] == 2
    assert [d["filename"] for d in client.get("/documents").json()] == ["handbook.pdf"]


def test_answer_cites_the_right_page(client, handbook):
    upload(client, handbook)
    body = client.post("/ask", json={"question": "How often are laptops replaced?"}).json()
    assert "every three years" in body["answer"]
    assert body["citations"][0]["filename"] == "handbook.pdf"
    assert body["citations"][0]["page"] == 2


def test_unrelated_question_gets_no_answer_and_no_citations(client, handbook):
    upload(client, handbook)
    body = client.post("/ask", json={"question": "Who won the cricket final?"}).json()
    assert body == {"answer": NO_ANSWER, "citations": []}


def test_ask_can_be_limited_to_one_document(client, handbook):
    upload(client, handbook)
    other = upload(client, make_pdf("Annual leave is 12 days for contractors."), "other.pdf")
    body = client.post(
        "/ask",
        json={"question": "How many days of annual leave?", "document_ids": [other.json()["id"]]},
    ).json()
    assert {c["filename"] for c in body["citations"]} == {"other.pdf"}


def test_deleted_document_is_no_longer_searched(client, handbook):
    document_id = upload(client, handbook).json()["id"]
    assert client.delete(f"/documents/{document_id}").status_code == 204
    assert client.delete(f"/documents/{document_id}").status_code == 404
    answer = client.post("/ask", json={"question": "How many days of annual leave?"}).json()
    assert answer["answer"] == NO_ANSWER


def test_rejects_files_that_are_not_pdfs(client):
    assert upload(client, b"hello").status_code == 422


def test_rejects_damaged_pdf(client):
    assert upload(client, b"%PDF-1.4 broken").status_code == 422


def test_rejects_pdf_without_text(client):
    response = upload(client, make_pdf(""))
    assert response.status_code == 422
    assert "OCR" in response.json()["detail"]


def test_rejects_oversized_file(client):
    assert upload(client, b"%PDF-" + b"0" * (1024 * 1024)).status_code == 413


def test_upload_strips_path_from_filename(client, handbook):
    assert upload(client, handbook, "../../etc/a.pdf").json()["filename"] == "a.pdf"


def test_question_is_validated(client):
    assert client.post("/ask", json={"question": "a"}).status_code == 422


def test_documents_survive_a_restart(settings, handbook):
    upload(TestClient(create_app(settings)), handbook)
    restarted = TestClient(create_app(settings))
    assert len(restarted.get("/documents").json()) == 1


def test_provider_failure_returns_502(client, handbook):
    upload(client, handbook)

    class FailingGenerator:
        def answer(self, question, sources):
            raise OpenAIError("secret details")

    client.app.state.service._generator = FailingGenerator()
    response = client.post("/ask", json={"question": "How often are laptops replaced?"})
    assert response.status_code == 502
    assert "secret" not in response.text
