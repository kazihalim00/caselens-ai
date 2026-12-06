"""PDF reading and text chunking."""

import re

import pymupdf


class PDFError(ValueError):
    """Raised when an uploaded file cannot be read as a PDF."""


def read_pdf_pages(content: bytes) -> list[str]:
    """Return the text of each page (index 0 = page 1)."""
    try:
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            return [page.get_text() for page in doc]
    except Exception as exc:  # pymupdf raises several error types for bad files
        raise PDFError("The file could not be read as a PDF.") from exc


def normalize_whitespace(text: str) -> str:
    """Collapse runs of spaces/newlines so chunks are not wasted on layout."""
    return re.sub(r"\s+", " ", text).strip()


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into fixed-size character windows that overlap.

    The overlap keeps a sentence that is cut at a chunk border readable
    in the next chunk, so retrieval does not lose its meaning.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(text), step):
        chunk = text[start : start + chunk_size]
        if chunk.strip():
            chunks.append(chunk)
        if start + chunk_size >= len(text):
            break
    return chunks
