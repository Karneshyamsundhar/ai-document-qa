"""PDF text extraction and chunking."""

import re
from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError


class InvalidPdfError(ValueError):
    """The upload is not a PDF we can extract text from."""


@dataclass(frozen=True)
class Chunk:
    page: int
    text: str


def extract_pages(data: bytes, max_pages: int = 500) -> list[str]:
    """Return the text of each page. Index 0 is page 1."""
    if not data.startswith(b"%PDF-"):
        raise InvalidPdfError("The file is not a PDF.")
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise InvalidPdfError("Password-protected PDFs are not supported.")
        if len(reader.pages) > max_pages:
            raise InvalidPdfError(f"The PDF has more than {max_pages} pages.")
        pages = [_normalise(page.extract_text() or "") for page in reader.pages]
    except InvalidPdfError:
        raise
    except (PyPdfError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise InvalidPdfError("The PDF is damaged and could not be read.") from exc

    if not any(pages):
        raise InvalidPdfError("No text found. Scanned PDFs need OCR first.")
    return pages


def chunk_pages(pages: list[str], size: int, overlap: int) -> list[Chunk]:
    """Split pages into overlapping chunks.

    Chunks never cross a page boundary, so every citation maps to exactly one page.
    """
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")
    return [
        Chunk(page=number, text=text)
        for number, page in enumerate(pages, start=1)
        for text in _split(page, size, overlap)
    ]


def _split(text: str, size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            end = _best_break(text, start, end)
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        # max() guarantees progress even if the break point falls inside the overlap.
        next_start = max(end - overlap, start + 1)
        # Begin on a word boundary rather than mid-word.
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return chunks


def _best_break(text: str, start: int, end: int) -> int:
    """Prefer ending at a sentence, then a word, in the second half of the window."""
    middle = start + (end - start) // 2
    for separator in (". ", "? ", "! ", " "):
        position = text.rfind(separator, middle, end)
        if position != -1:
            return position + 1
    return end


def _normalise(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines
    return re.sub(r"\s+", " ", text).strip()
