import pytest

from app.pdf import PDFError, chunk_spans, chunk_text, normalize_whitespace, read_pdf_pages
from tests.conftest import make_pdf

WORDS = " ".join(f"word{i}" for i in range(300))


def test_consecutive_chunks_overlap():
    chunks = chunk_text(WORDS, chunk_size=200, overlap=50)
    for first, second in zip(chunks, chunks[1:], strict=False):
        assert second.split()[0] in first.split()


def test_chunks_never_cut_words():
    words = set(WORDS.split())
    for chunk in chunk_text(WORDS, chunk_size=200, overlap=50):
        assert set(chunk.split()) <= words
        assert len(chunk) <= 200


def test_spans_rebuild_the_original_text():
    text = ""
    for start, chunk in chunk_spans(WORDS, chunk_size=200, overlap=50):
        assert WORDS[start : start + len(chunk)] == chunk
        text += chunk[len(text) - start :]
    assert text == WORDS


def test_a_single_long_word_is_still_split():
    chunks = chunk_text("x" * 1000, chunk_size=300, overlap=50)
    assert "".join(c[50:] if i else c for i, c in enumerate(chunks)) == "x" * 1000


def test_short_text_is_a_single_chunk():
    assert chunk_text("hello", chunk_size=500, overlap=100) == ["hello"]


def test_blank_text_gives_no_chunks():
    assert chunk_text("   ", chunk_size=500, overlap=100) == []
    assert chunk_text("", chunk_size=500, overlap=100) == []


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_invalid_chunk_settings_are_rejected(size, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=size, overlap=overlap)


def test_normalize_whitespace():
    assert normalize_whitespace("a \n\n b\t c ") == "a b c"


def test_read_pdf_pages_returns_text_per_page():
    pages = read_pdf_pages(make_pdf(["first page", "second page"]))
    assert len(pages) == 2
    assert "second page" in pages[1]


def test_read_pdf_pages_rejects_non_pdf():
    with pytest.raises(PDFError):
        read_pdf_pages(b"not a pdf")
