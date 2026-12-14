"""Rules that make real papers (arXiv, journals) parse correctly."""

from pathlib import Path

from socraticrag.ingest.chunking import chunk_document, is_heading
from socraticrag.ingest.media import (
    _CAPTION,
    MediaItem,
    describe,
    extract_media,
    is_equation,
)
from socraticrag.ingest.pdf import (
    ARXIV_STAMP,
    ParsedDocument,
    TextBlock,
    body_font_size,
    join_lines,
    order_blocks,
)
from socraticrag.llm.fake import FakeLLM
from tests.conftest import SAMPLE_PDF


def _b(text: str, x0: float, y0: float, x1: float, size: float = 10, page: int = 1) -> TextBlock:
    return TextBlock(page, text, size, False, (x0, y0, x1, y0 + 10))


def test_dehyphenation() -> None:
    assert join_lines(["a repre-", "sentation of"]) == "a representation of"
    assert join_lines(["left-to-", "right model"]) == "left-to-right model"
    assert join_lines(["see Section-", "3"]) == "see Section- 3"
    assert join_lines(["LARGE LAN-", "GUAGE MODELS"]) == "LARGE LANGUAGE MODELS"


def test_two_column_reading_order_with_full_width_separator() -> None:
    blocks = [
        _b("Title across the page", 100, 10, 500),
        _b("L1", 50, 100, 290),
        _b("R1", 320, 100, 560),
        _b("L2", 50, 200, 290),
        _b("R2", 320, 200, 560),
        _b("Figure 1: wide caption", 50, 300, 560),
        _b("L3", 50, 400, 290),
        _b("R3", 320, 400, 560),
    ]
    order = [b.text for b in order_blocks(blocks, 612)]
    assert order == [
        "Title across the page",
        "L1",
        "L2",
        "R1",
        "R2",
        "Figure 1: wide caption",
        "L3",
        "R3",
    ]


def test_arxiv_side_stamp_pattern() -> None:
    assert ARXIV_STAMP.match("arXiv:1810.04805v2 [cs.CL] 24 May 2019")
    assert not ARXIV_STAMP.match("see arXiv:1810.04805 for details")


def test_body_size_ignores_many_tiny_label_blocks() -> None:
    labels = [_b(str(i), 0, 0, 5, size=5) for i in range(50)]
    prose = [_b("x" * 400, 0, 0, 300, size=10) for _ in range(5)]
    assert body_font_size(labels + prose) == 10


def test_headings_in_real_styles() -> None:
    body = 10.0
    assert is_heading(_b("1 INTRODUCTION", 0, 0, 100, size=9.6), body)  # ICLR small caps
    assert is_heading(_b("3.2 Fine-tuning BERT", 0, 0, 100), body)
    assert is_heading(_b("4.2 SQuAD v1.1", 0, 0, 100), body)
    assert is_heading(_b("References", 0, 0, 100), body)
    assert not is_heading(_b("BERTBASE 81.6 - BERTLARGE 86.6 86.3", 0, 0, 100), body)
    assert not is_heading(_b("2012 Directit +", 0, 0, 100), body)
    assert not is_heading(_b("• Batch size: 16, 32", 0, 0, 100), body)


def test_references_are_separated_and_appendix_resumes() -> None:
    blocks = [
        _b("1 Introduction", 0, 0, 100),
        _b("Body text of the paper that is long enough to be a paragraph.", 0, 20, 500),
        _b("References", 0, 40, 100),
        _b("[1] A. Author. A paper title. In Proc. Conf., 2020.", 0, 60, 500),
        _b("Bold Author Name", 0, 80, 100, size=12),
        _b("[2] B. Author. Another paper. Journal, 2021.", 0, 100, 500),
        _b("A Appendix Details", 0, 120, 200),
        _b("Appendix prose that continues the paper after the bibliography.", 0, 140, 500),
    ]
    chunks = chunk_document(ParsedDocument(blocks, 1, None, 10.0))
    kinds = [(c.section, c.kind) for c in chunks]
    assert kinds == [
        ("1 Introduction", "text"),
        ("References", "references"),
        ("A Appendix Details", "text"),
    ]


def test_caption_labels() -> None:
    for caption in (
        "Table I: Wages",
        "Table S1. Data",
        "TABLE IV",
        "Fig. 3. Loss",
        "Figure 2: Model",
    ):
        assert _CAPTION["table"].match(caption) or _CAPTION["figure"].match(caption), caption
    assert not _CAPTION["table"].match("Table I reports estimates of the model")


def test_prose_with_inline_maths_is_not_an_equation() -> None:
    sentence = "where the learning rate is set so that the update remains stable, i.e. x = y + z"
    assert not is_equation(TextBlock(1, sentence, 10, False, font="CMMI10"), 10)
    assert is_equation(
        TextBlock(1, "L(θ) = Σ_i log p(y_i | x_i) (3)", 10, False, font="CMMI10"), 10
    )


def test_equation_cap_keeps_numbered_first(tmp_path: Path) -> None:
    from socraticrag.ingest.pdf import parse_pdf

    doc = parse_pdf(SAMPLE_PDF)
    eq = TextBlock(2, "a = b + c (7)", 10, False, (60, 500, 300, 510), "CMMI10")
    plain = TextBlock(2, "d = e + f", 10, False, (60, 520, 300, 530), "CMMI10")
    result = extract_media(
        SAMPLE_PDF, [*doc.blocks, plain, eq], doc.body_size, tmp_path, max_equations=1
    )
    assert [i.raw_text for i in result.items if i.kind == "equation"] == ["a = b + c (7)"]


def test_describe_respects_call_budget() -> None:
    llm = FakeLLM()
    items = [MediaItem("equation", 1, (0, 0, 1, 1), raw_text="x = 1")] + [
        MediaItem("figure", 1, (0, 0, 1, 1), caption=f"Figure {i}") for i in range(3)
    ]
    describe(items, llm, max_calls=2)
    assert len(llm.calls) == 2
    assert items[0].description == "x = 1"  # equations come last in the budget
