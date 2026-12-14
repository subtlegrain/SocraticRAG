from pathlib import Path

from socraticrag.deps import LLMError
from socraticrag.ingest.media import MediaItem, describe, extract_media, is_equation, media_text
from socraticrag.ingest.pdf import TextBlock, parse_pdf
from socraticrag.llm.fake import FakeLLM
from tests.conftest import SAMPLE_PDF


def test_extracts_one_of_each_with_captions(tmp_path: Path) -> None:
    parsed = parse_pdf(SAMPLE_PDF)
    result = extract_media(SAMPLE_PDF, parsed.blocks, parsed.body_size, tmp_path)
    kinds = {(i.kind, i.page) for i in result.items}
    assert kinds == {("equation", 2), ("figure", 3), ("table", 4)}
    table = next(i for i in result.items if i.kind == "table")
    assert table.caption and table.caption.startswith("Table 1")
    assert table.rows[0] == ["Layer type", "Cost per layer", "Sequential ops", "Max path length"]
    assert all(Path(i.image_path or "").is_file() for i in result.items)
    assert any(b.text == "Head 1" for b in result.consumed)


def test_equation_heuristic() -> None:
    assert is_equation(TextBlock(1, "E = mc^2", 10, False, font="CMMI10"), 10)
    assert is_equation(TextBlock(1, "y = (a + b) * c^2 / d", 10, False), 10)
    assert not is_equation(
        TextBlock(1, "We set the learning rate = 0.1 for all runs.", 10, False), 10
    )


class _BrokenLLM(FakeLLM):
    def generate_structured(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        raise LLMError("vision down")


def test_describe_falls_back_to_caption() -> None:
    item = MediaItem("figure", 1, (0, 0, 1, 1), caption="Figure 2: Loss curve")
    describe([item], _BrokenLLM())
    assert item.description == "Figure 2: Loss curve"


def test_table_text_includes_markdown() -> None:
    item = MediaItem("table", 1, (0, 0, 1, 1), caption="Table 1", rows=[["a", "b"], ["1", "2"]])
    assert "| a | b |\n|---|---|\n| 1 | 2 |" in media_text(item)
