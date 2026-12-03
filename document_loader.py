"""Modules 1 and 2: validate PDFs and extract text page by page with metadata."""
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader

MAX_FILE_SIZE_MB = 10


class DocumentError(ValueError):
    """Raised for invalid or unreadable documents (message is safe to show the user)."""


@dataclass
class Page:
    doc: str
    page: int  # 1-based page number
    text: str


def validate_pdf(name: str, size_bytes: int) -> None:
    if not name.lower().endswith(".pdf"):
        raise DocumentError(f"{name}: only PDF files are supported.")
    if size_bytes == 0:
        raise DocumentError(f"{name}: the file is empty.")
    if size_bytes > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise DocumentError(f"{name}: file is larger than {MAX_FILE_SIZE_MB} MB.")


def _tidy(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"-\n(?=[a-z])", "", text)      # re-join words hyphenated across lines
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(name: str, data: bytes) -> list:
    """Read every page; empty pages are skipped safely. Works on bytes (nothing saved to disk)."""
    validate_pdf(name, len(data))
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError(f"{name}: the PDF is password protected.")
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            try:
                text = _tidy(page.extract_text() or "")
            except Exception:
                text = ""
            if text:
                pages.append(Page(doc=name, page=i, text=text))
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{name}: could not read this PDF (it may be corrupted).") from exc
    if not pages:
        raise DocumentError(
            f"{name}: no text found. Scanned PDFs need OCR, which is an optional extension."
        )
    return pages
