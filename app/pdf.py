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


def chunk_spans(text: str, chunk_size: int = 500, overlap: int = 100) -> list[tuple[int, str]]:
    """Split text into overlapping windows of about `chunk_size` characters.

    Returns (start_offset, chunk) pairs. Windows end and start on word
    boundaries, so no chunk begins or ends in the middle of a word. The
    overlap keeps a sentence that is cut at a border readable in the next
    chunk, so retrieval does not lose its meaning. The start offset lets us
    rebuild the original text later.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    spans = []
    start, n = 0, len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            cut = text.rfind(" ", start + chunk_size // 2, end + 1)
            if cut != -1:
                end = cut  # finish at the last space instead of mid-word
        chunk = text[start:end]
        if chunk.strip():
            spans.append((start, chunk))
        if end >= n:
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start - 1, end)
        start = space + 1 if space != -1 else next_start  # begin at a word start
    return spans


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Same as `chunk_spans`, without the offsets."""
    return [chunk for _, chunk in chunk_spans(text, chunk_size, overlap)]
