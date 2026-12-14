from pathlib import Path

from socraticrag.deps import LLMError
from socraticrag.ingest.language import (
    PageTranscription,
    TranscribedBlock,
    detect_language,
    garbled_ratio,
    repair_garbled_pages,
)
from socraticrag.ingest.pdf import parse_pdf
from socraticrag.llm.fake import FakeLLM
from tests.conftest import FIXTURES
from tests.fixtures.make_nepali_pdf import build

NEPALI_PDF = FIXTURES / "nepali_sample.pdf"


def test_detects_languages() -> None:
    assert detect_language("ध्यान संयन्त्र उपयोगी हुन्छ र यो सरल छ।") == "ne"
    assert detect_language("यह एक परीक्षण है और यह सरल है।") == "hi"
    assert detect_language("Attention is all you need.") == "en"
    assert detect_language("123 ...") == "und"


def test_clean_nepali_text_is_not_garbled() -> None:
    text = " ".join(b.text for b in parse_pdf(NEPALI_PDF).blocks)
    assert garbled_ratio(text) == 0.0
    assert "स्केल गरिएको डट-प्रोडक्ट ध्यान" in text


def test_shaped_pdf_is_detected_and_transcribed(tmp_path: Path) -> None:
    shaped = build(tmp_path / "shaped.pdf", shaped=True)
    doc = parse_pdf(shaped)
    assert garbled_ratio(" ".join(b.text for b in doc.blocks)) > 0.02

    pages = [
        PageTranscription(
            blocks=[
                TranscribedBlock(text=f"शीर्षक {n}", is_heading=True),
                TranscribedBlock(text="पाठ।"),
            ]
        )
        for n in range(1, 4)
    ]
    llm = FakeLLM(list(pages))
    repaired = repair_garbled_pages(shaped, doc, llm)
    assert [b.text for b in repaired.blocks if b.page == 2] == ["शीर्षक 2", "पाठ।"]
    assert repaired.title == "शीर्षक 1"
    assert len(llm.calls) == 3


class _NoVision(FakeLLM):
    def generate_structured(self, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        raise LLMError("no vision")


def test_transcription_failure_keeps_extracted_text(tmp_path: Path) -> None:
    shaped = build(tmp_path / "shaped.pdf", shaped=True)
    doc = parse_pdf(shaped)
    assert repair_garbled_pages(shaped, doc, _NoVision()).blocks == doc.blocks
