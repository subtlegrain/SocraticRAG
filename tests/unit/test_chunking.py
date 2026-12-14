from socraticrag.ingest.chunking import chunk_document, is_heading
from socraticrag.ingest.pdf import ParsedDocument, TextBlock, parse_pdf
from tests.conftest import SAMPLE_PDF


def _doc(blocks: list[TextBlock], pages: int = 1) -> ParsedDocument:
    return ParsedDocument(blocks=blocks, num_pages=pages, title=None, body_size=10.0)


def test_heading_detection_uses_typography() -> None:
    assert is_heading(TextBlock(1, "2 Method", 13.0, True), 10.0)
    assert is_heading(TextBlock(1, "Results", 10.0, True), 10.0)
    assert not is_heading(TextBlock(1, "A normal sentence ends here.", 10.0, False), 10.0)
    assert not is_heading(TextBlock(1, "x" * 200, 14.0, True), 10.0)


def test_chunks_never_cross_sections() -> None:
    blocks = [
        TextBlock(1, "1 Intro", 13, True),
        TextBlock(1, "Intro text.", 10, False),
        TextBlock(2, "2 Method", 13, True),
        TextBlock(2, "Method text.", 10, False),
    ]
    chunks = chunk_document(_doc(blocks, 2))
    assert [(c.section, c.text, c.page_start) for c in chunks] == [
        ("1 Intro", "Intro text.", 1),
        ("2 Method", "Method text.", 2),
    ]


def test_long_section_split_with_sentence_overlap() -> None:
    sentences = " ".join(f"Sentence number {i} is here." for i in range(60))
    chunks = chunk_document(_doc([TextBlock(1, sentences, 10, False)]), max_chars=300)
    assert len(chunks) > 1
    assert all(len(c.text) <= 450 for c in chunks)
    first_tail = chunks[0].text.rsplit(". ", 1)[-1]
    assert chunks[1].text.startswith(first_tail.rstrip("."))


def test_running_headers_and_page_numbers_dropped() -> None:
    blocks = [
        b
        for page in range(1, 5)
        for b in (
            TextBlock(page, "Journal of Tests", 8, False),
            TextBlock(page, str(page), 8, False),
            TextBlock(page, f"Body text on page {page}.", 10, False),
        )
    ]
    text = " ".join(c.text for c in chunk_document(_doc(blocks, 4)))
    assert "Journal of Tests" not in text
    assert "Body text on page 4." in text


def test_sample_pdf_sections_and_pages() -> None:
    chunks = chunk_document(parse_pdf(SAMPLE_PDF))
    by_section = {c.section: c.page_start for c in chunks}
    assert by_section["2.1 Why Divide by the Square Root of d_k"] == 2
    assert by_section["4 Positional Encoding"] == 3
    assert by_section["5 Computational Complexity"] == 4
