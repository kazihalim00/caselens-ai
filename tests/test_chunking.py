import pytest

from app.pdf import PDFError, chunk_text, normalize_whitespace, read_pdf_pages
from tests.conftest import make_pdf


def test_chunks_overlap_by_the_given_amount():
    text = "".join(str(i % 10) for i in range(1000))
    chunks = chunk_text(text, chunk_size=500, overlap=100)
    assert chunks[0][-100:] == chunks[1][:100]


def test_chunks_cover_the_whole_text():
    text = "abcdefghij" * 37
    chunks = chunk_text(text, chunk_size=50, overlap=10)
    assert chunks[0].startswith("abc")
    assert text.endswith(chunks[-1])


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
