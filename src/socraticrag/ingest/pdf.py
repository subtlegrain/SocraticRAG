"""PDF text extraction with PyMuPDF, keeping page numbers and font cues.

Each text block keeps its page, font size and boldness, so the chunker can
find section headings from typography instead of guessing from text alone.
"""

from __future__ import annotations

import re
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


LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
        "\u00ad": "",
    }
)
ARXIV_STAMP = re.compile(
    r"^arXiv:\d{4}\.\d{4,5}(v\d+)?\s*(\[[^\]]+\])?\s*(\d{1,2}\s+\w{3}\s+\d{4})?$"
)
# Extract with ligatures expanded (no "TEXT_PRESERVE_LIGATURES"), whitespace kept.
TEXT_FLAGS = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_LIGATURES


def join_lines(lines: list[str]) -> str:
    """Join a block's lines, repairing words split by a line-end hyphen.

    "repre-" + "sentation" becomes "representation"; a compound that already
    has a hyphen keeps it ("left-to-" + "right" -> "left-to-right"); a line
    ending in a hyphen before an uppercase word or a number keeps the hyphen.

    Args:
        lines: Line texts in order.

    Returns:
        The block text.
    """
    out = ""
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        both_upper = out[-2:-1].isupper() and line[:1].isupper() and line[1:2].isupper()
        if (
            out.endswith("-")
            and len(out) > 1
            and out[-2].isalpha()
            and (line[0].islower() or both_upper)
        ):
            fragment = out.rsplit(" ", 1)[-1]
            out = out if "-" in fragment[:-1] else out[:-1]
            out += line
        else:
            out = f"{out} {line}" if out else line
    return " ".join(out.split())


def _horizontal(line: dict[str, Any]) -> bool:
    """False for rotated lines (arXiv side stamp, rotated axis labels)."""
    direction = line.get("dir", (1.0, 0.0))
    return abs(float(direction[1])) < 0.2 and float(direction[0]) > 0


def _block_from_dict(page_no: int, block: dict[str, Any]) -> TextBlock | None:
    lines = [ln for ln in block.get("lines", []) if _horizontal(ln)]
    spans = [span for line in lines for span in line.get("spans", [])]
    text = join_lines(
        ["".join(span.get("text", "") for span in line.get("spans", [])) for line in lines]
    ).translate(LIGATURES)
    if not text or not spans or ARXIV_STAMP.match(text):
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
    xs = [float(v) for ln in lines for v in (ln["bbox"][0], ln["bbox"][2])]
    ys = [float(v) for ln in lines for v in (ln["bbox"][1], ln["bbox"][3])]
    return TextBlock(
        page=page_no,
        text=text,
        size=round(size, 1),
        bold=bold_chars * 2 > sum(weights),
        bbox=(min(xs), min(ys), max(xs), max(ys)),
        font=font,
    )


def order_blocks(blocks: list[TextBlock], page_width: float) -> list[TextBlock]:
    """Reading order that handles one- and two-column layouts.

    Blocks wholly in the left or right half are column blocks; anything that
    spans the gutter (titles, abstracts, wide figures and captions, centred
    equations) is full-width and acts as a separator. Between separators the
    left column is read top to bottom, then the right column.

    Args:
        blocks: Blocks of one page.
        page_width: Page width in points.

    Returns:
        Blocks in reading order.
    """
    mid = page_width / 2
    ordered: list[TextBlock] = []
    left: list[TextBlock] = []
    right: list[TextBlock] = []

    def flush() -> None:
        ordered.extend(sorted(left, key=lambda b: b.bbox[1]))
        ordered.extend(sorted(right, key=lambda b: b.bbox[1]))
        left.clear()
        right.clear()

    for block in sorted(blocks, key=lambda b: (b.bbox[1], b.bbox[0])):
        x0, _, x1, _ = block.bbox
        if x1 <= mid + 12:
            left.append(block)
        elif x0 >= mid - 12:
            right.append(block)
        else:
            flush()
            ordered.append(block)
    flush()
    return ordered


def body_font_size(blocks: list[TextBlock]) -> float:
    """Font size carrying the most characters (character-weighted median).

    A plain median over blocks is skewed by figure tick labels and table cells,
    which are many small blocks with little text.

    Args:
        blocks: All text blocks.

    Returns:
        The body text size in points.
    """
    weighted = sorted((b.size, len(b.text)) for b in blocks)
    half = sum(n for _, n in weighted) / 2
    running = 0
    for size, n in weighted:
        running += n
        if running >= half:
            return size
    return weighted[-1][0]


def _title(doc: Any, blocks: list[TextBlock]) -> str | None:
    """PDF metadata title if it looks real, else the largest text on page 1."""
    meta = str((doc.metadata or {}).get("title") or "").strip()
    junk = ("untitled", "microsoft word", ".dvi", ".tex", ".pdf", "arxiv")
    if len(meta) > 10 and not any(j in meta.lower() for j in junk):
        return meta
    first = [b for b in blocks if b.page == 1 and 10 < len(b.text) < 300]
    return max(first, key=lambda b: b.size).text if first else None


def _page_blocks(page: Any) -> list[TextBlock]:
    raw_blocks = page.get_text("dict", flags=TEXT_FLAGS)["blocks"]
    parsed = (_block_from_dict(page.number + 1, raw) for raw in raw_blocks if raw.get("type") == 0)
    return [b for b in parsed if b is not None]


def parse_pdf(path: Path) -> ParsedDocument:
    """Extract text blocks from a PDF in reading order.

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
            block for page in doc for block in order_blocks(_page_blocks(page), page.rect.width)
        ]
        num_pages = doc.page_count
        title = _title(doc, blocks)
    if not blocks:
        raise ParsingError("No extractable text (scanned PDF?)")
    body_size = body_font_size(blocks)
    return ParsedDocument(blocks=blocks, num_pages=num_pages, title=title, body_size=body_size)


if __name__ == "__main__":
    import sys

    parsed = parse_pdf(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/sample.pdf"))
    print(parsed.title, parsed.num_pages, "pages", len(parsed.blocks), "blocks")
    for b in parsed.blocks[:8]:
        print(f"p{b.page} {b.size}{'B' if b.bold else ''}: {b.text[:70]}")
