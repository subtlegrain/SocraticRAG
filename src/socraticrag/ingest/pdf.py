"""PDF text extraction with PyMuPDF, keeping page numbers and font cues.

Each text block keeps its page, font size and boldness, so the chunker can
find section headings from typography instead of guessing from text alone.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pymupdf

from socraticrag.deps import ParsingError


@dataclass(frozen=True)
class TextBlock:
    """A paragraph-like block of text on one page.

    Attributes:
        page: 1-based page number.
        text: Block text with internal line breaks joined by spaces.
        size: Dominant font size in points.
        bold: True if most characters are bold.
        bbox: (x0, y0, x1, y1) in PDF points.
        font: Dominant font name (used to spot math and monospace).
    """

    page: int
    text: str
    size: float
    bold: bool
    bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    font: str = ""


@dataclass(frozen=True)
class ParsedDocument:
    """Result of parsing one PDF.

    Attributes:
        blocks: Text blocks in reading order.
        num_pages: Page count.
        title: Best-guess title (largest text on page 1), if any.
        body_size: Median font size of body text.
    """

    blocks: list[TextBlock]
    num_pages: int
    title: str | None
    body_size: float


def _block_from_dict(page_no: int, block: dict[str, object]) -> TextBlock | None:
    lines = block.get("lines")
    if not isinstance(lines, list):
        return None
    spans = [span for line in lines for span in line.get("spans", [])]
    text = " ".join(
        "".join(span.get("text", "") for span in line.get("spans", [])).strip() for line in lines
    ).strip()
    if not text or not spans:
        return None
    weights = [len(span.get("text", "")) or 1 for span in spans]
    sizes = [float(span.get("size", 0.0)) for span in spans]
    size = max(
        set(sizes), key=lambda s: sum(w for w, z in zip(weights, sizes, strict=True) if z == s)
    )
    bold_chars = sum(
        w
        for w, span in zip(weights, spans, strict=True)
        if int(span.get("flags", 0)) & 16 or "bold" in str(span.get("font", "")).lower()
    )
    fonts = [str(span.get("font", "")) for span in spans]
    font = max(
        set(fonts), key=lambda f: sum(w for w, g in zip(weights, fonts, strict=True) if g == f)
    )
    raw_bbox = block.get("bbox")
    x0, y0, x1, y1 = (
        (float(v) for v in raw_bbox) if isinstance(raw_bbox, (list, tuple)) else (0, 0, 0, 0)
    )
    return TextBlock(
        page=page_no,
        text=" ".join(text.split()),
        size=round(size, 1),
        bold=bold_chars * 2 > sum(weights),
        bbox=(x0, y0, x1, y1),
        font=font,
    )


def parse_pdf(path: Path) -> ParsedDocument:
    """Extract text blocks from a PDF.

    Args:
        path: PDF file on disk.

    Returns:
        The parsed document.

    Raises:
        ParsingError: The file is not a readable PDF, is encrypted, or has no text layer.
    """
    try:
        doc: Any = pymupdf.open(path)
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ParsingError(f"Not a readable PDF: {path.name}") from exc
    with doc:
        if doc.needs_pass:
            raise ParsingError("Encrypted PDFs are not supported")
        blocks = [
            parsed
            for page in doc
            for raw in page.get_text("dict", sort=True)["blocks"]
            if raw.get("type") == 0 and (parsed := _block_from_dict(page.number + 1, raw))
        ]
        num_pages = doc.page_count
    if not blocks:
        raise ParsingError("No extractable text (scanned PDF?)")
    body_size = statistics.median(b.size for b in blocks)
    first_page = [b for b in blocks if b.page == 1 and len(b.text) < 300]
    title = max(first_page, key=lambda b: b.size).text if first_page else None
    return ParsedDocument(blocks=blocks, num_pages=num_pages, title=title, body_size=body_size)


if __name__ == "__main__":
    import sys

    parsed = parse_pdf(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/sample.pdf"))
    print(parsed.title, parsed.num_pages, "pages", len(parsed.blocks), "blocks")
    for b in parsed.blocks[:8]:
        print(f"p{b.page} {b.size}{'B' if b.bold else ''}: {b.text[:70]}")
