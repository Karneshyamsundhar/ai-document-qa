"""HTTP API."""

import logging
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.responses import FileResponse, JSONResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingestion import InvalidPdfError
from app.providers import build_providers
from app.service import DocumentQAService
from app.vector_store import VectorStore

logger = logging.getLogger(__name__)
INDEX_PAGE = Path(__file__).parent / "static" / "index.html"


class DocumentOut(BaseModel):
    id: str
    filename: str
    pages: int
    chunks: int
    created_at: str


class QuestionIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] | None = Field(
        default=None, max_length=100, description="Limit the search to these documents."
    )


class CitationOut(BaseModel):
    number: int
    document_id: str
    filename: str
    page: int
    excerpt: str
    score: float


class AnswerOut(BaseModel):
    answer: str
    citations: list[CitationOut]


def get_service(request: Request) -> DocumentQAService:
    return request.app.state.service


Service = Annotated[DocumentQAService, Depends(get_service)]


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    app = FastAPI(
        title="AI Document Q&A Service",
        description="Upload PDFs and ask questions. Answers cite the file and page.",
        version="1.0.0",
    )
    embedder, generator = build_providers(settings)
    app.state.service = DocumentQAService(
        settings, VectorStore(settings.database_path), embedder, generator
    )
    max_bytes = settings.max_upload_mb * 1024 * 1024

    @app.exception_handler(OpenAIError)
    def provider_error(_: Request, exc: OpenAIError) -> JSONResponse:
        logger.error("LLM provider error: %s", exc)
        return JSONResponse({"detail": "The AI provider is unavailable. Try again."}, 502)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(INDEX_PAGE)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "mode": "offline" if settings.offline else "llm"}

    @app.post("/documents", status_code=status.HTTP_201_CREATED)
    def upload_document(service: Service, file: Annotated[UploadFile, File()]) -> DocumentOut:
        data = file.file.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB.")
        filename = Path((file.filename or "document.pdf").replace("\\", "/")).name[:255]
        try:
            record = service.ingest(filename, data)
        except InvalidPdfError as exc:
            raise HTTPException(422, str(exc)) from exc
        return DocumentOut(**vars(record))

    @app.get("/documents")
    def list_documents(service: Service) -> list[DocumentOut]:
        return [DocumentOut(**vars(record)) for record in service.list_documents()]

    @app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
    def delete_document(document_id: str, service: Service) -> None:
        if not service.delete_document(document_id):
            raise HTTPException(404, "Document not found.")

    @app.post("/ask")
    def ask(body: QuestionIn, service: Service) -> AnswerOut:
        answer = service.ask(body.question, body.document_ids)
        return AnswerOut(
            answer=answer.text,
            citations=[
                CitationOut(
                    number=c.number,
                    document_id=c.hit.document_id,
                    filename=c.hit.filename,
                    page=c.hit.page,
                    excerpt=c.hit.text,
                    score=round(c.hit.score, 3),
                )
                for c in answer.citations
            ],
        )

    return app
