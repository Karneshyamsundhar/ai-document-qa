import pytest
from fastapi.testclient import TestClient
from fpdf import FPDF

from app.config import Settings
from app.main import create_app


def make_pdf(*pages: str) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        if text:
            pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


@pytest.fixture
def handbook() -> bytes:
    return make_pdf(
        "Employees receive 24 days of paid annual leave each year. "
        "Unused leave expires on 31 March.",
        "The office is open from 9 am to 6 pm. Laptops are replaced every three years.",
    )


@pytest.fixture
def settings(tmp_path) -> Settings:
    # An empty key selects the offline providers: tests are free and deterministic.
    return Settings(
        _env_file=None,
        openai_api_key="",
        database_path=str(tmp_path / "test.db"),
        max_upload_mb=1,
    )


@pytest.fixture
def client(settings) -> TestClient:
    return TestClient(create_app(settings))
