"""Render original PDF pages, optionally highlighting a cited passage.

Students should be able to check any answer against the paper itself. The
cited chunk's text was normalised during parsing (ligatures, hyphenation), so
it is located on the page by searching a few short word windows from its
start; every hit is painted with a translucent highlight.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pymupdf

from socraticrag.deps import NotFoundError, ParsingError

ZOOM = 1.6
MAX_PIXELS = 2000  # longest side of a rendered page
HIGHLIGHT = (1.0, 0.85, 0.1)
WINDOW_WORDS = 6


def _probes(text: str) -> list[str]:
    """Short phrases from the start of the passage, tried in order."""
    words = text.split()
    return [
        " ".join(words[i : i + WINDOW_WORDS])
        for i in range(0, min(len(words), 4 * WINDOW_WORDS), WINDOW_WORDS)
        if len(words[i : i + WINDOW_WORDS]) >= 3
    ]


def render_page(pdf_path: Path, page_number: int, highlight_text: str | None = None) -> bytes:
    """Render one page to PNG.

    Args:
        pdf_path: Source PDF.
        page_number: 1-based page.
        highlight_text: Passage to highlight, if any.

    Returns:
        PNG bytes.

    Raises:
        NotFoundError: The page does not exist.
        ParsingError: The PDF cannot be opened.
    """
    try:
        doc: Any = pymupdf.open(pdf_path)
    except (pymupdf.FileDataError, RuntimeError) as exc:
        raise ParsingError("Cannot open the paper's PDF") from exc
    with doc:
        if not 1 <= page_number <= doc.page_count:
            raise NotFoundError(f"Page {page_number} does not exist")
        page = doc[page_number - 1]
        if highlight_text:
            hits = [quad for probe in _probes(highlight_text) for quad in page.search_for(probe)]
            for rect in hits:
                page.draw_rect(rect, color=None, fill=HIGHLIGHT, fill_opacity=0.35, overlay=True)
        # Cap the output size: a crafted PDF can declare a page of 200 x 200 inches.
        zoom = min(ZOOM, MAX_PIXELS / max(page.rect.width, page.rect.height, 1.0))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
        png: bytes = pixmap.tobytes("png")
        return png


if __name__ == "__main__":
    png = render_page(
        Path("tests/fixtures/sample.pdf"), 2, "Attention can be read as a soft lookup"
    )
    print("rendered page 2:", len(png), "bytes")
