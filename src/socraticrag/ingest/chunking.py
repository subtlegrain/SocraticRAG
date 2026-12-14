"""Structure-aware chunking: sections first, then size.

Chunks never cross a section boundary, so each one is about one topic and
carries its heading. Within a section, paragraphs are packed up to
`max_chars`; an oversized paragraph is split on sentence ends. One sentence of
overlap keeps a definition and its use from landing in different chunks.
Repeated running headers/footers and bare page numbers are dropped.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

from socraticrag.ingest.pdf import ParsedDocument, TextBlock

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_NUMBERED_HEADING = re.compile(r"^(\d+(\.\d+)*\.?|[IVX]+\.)\s+\S")
_PAGE_NUMBER = re.compile(r"^(page\s*)?\d{1,4}(\s*/\s*\d{1,4})?$", re.IGNORECASE)


@dataclass(frozen=True)
class TextChunk:
    """A chunk ready for embedding.

    Attributes:
        ordinal: Position in the document, from 0.
        section: Heading of the enclosing section, if any.
        page_start: First page the text comes from.
        page_end: Last page the text comes from.
        text: Chunk body.
    """

    ordinal: int
    section: str | None
    page_start: int
    page_end: int
    text: str


def is_heading(block: TextBlock, body_size: float) -> bool:
    """Decide whether a block is a section heading from typography and shape.

    Args:
        block: Candidate block.
        body_size: Median body font size of the document.

    Returns:
        True for short, larger-or-bold lines that do not read like a sentence.
    """
    text = block.text
    if len(text) > 120 or text.endswith((".", ",", ";", ":")) and not _NUMBERED_HEADING.match(text):
        return False
    larger = block.size >= body_size * 1.15
    return larger or (block.bold and (len(text.split()) <= 12))


def _drop_furniture(blocks: list[TextBlock], num_pages: int) -> list[TextBlock]:
    """Remove page numbers and text repeated on most pages (running headers)."""
    counts = Counter(b.text for b in blocks)
    repeated = {t for t, n in counts.items() if num_pages >= 3 and n >= max(3, num_pages // 2)}
    return [b for b in blocks if b.text not in repeated and not _PAGE_NUMBER.match(b.text)]


def _split_long(text: str, max_chars: int) -> list[str]:
    """Split one paragraph on sentence ends into pieces of at most ~max_chars."""
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    current = ""
    for sentence in _SENTENCE_END.split(text):
        if current and len(current) + len(sentence) + 1 > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    # A single sentence longer than max_chars is hard-split on whitespace.
    return [
        part
        for piece in pieces
        for part in ([piece] if len(piece) <= max_chars * 1.5 else _hard_split(piece, max_chars))
    ]


def _hard_split(text: str, max_chars: int) -> list[str]:
    words, out, current = text.split(), [], ""
    for word in words:
        if current and len(current) + len(word) + 1 > max_chars:
            out.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    return [*out, current] if current else out


def _last_sentence(text: str) -> str:
    tail = _SENTENCE_END.split(text)[-1]
    return tail if len(tail) < 300 else ""


def chunk_document(doc: ParsedDocument, max_chars: int = 1200) -> list[TextChunk]:
    """Turn parsed blocks into section-bounded chunks.

    Args:
        doc: Output of `parse_pdf`.
        max_chars: Soft upper bound on chunk length.

    Returns:
        Chunks in reading order, each with its section and page range.
    """
    chunks: list[TextChunk] = []
    section: str | None = None
    buf: list[tuple[int, str]] = []  # (page, paragraph piece)

    def flush(carry: bool) -> None:
        nonlocal buf
        if not buf:
            return
        text = " ".join(p for _, p in buf)
        chunks.append(
            TextChunk(len(chunks), section, min(p for p, _ in buf), max(p for p, _ in buf), text)
        )
        tail = _last_sentence(text) if carry else ""
        buf = [(buf[-1][0], tail)] if tail and tail != text else []

    for block in _drop_furniture(doc.blocks, doc.num_pages):
        if block.text == doc.title and block.page == 1:
            continue
        if is_heading(block, doc.body_size):
            flush(carry=False)
            section = block.text
            continue
        for piece in _split_long(block.text, max_chars):
            size = sum(len(p) + 1 for _, p in buf)
            if buf and size + len(piece) > max_chars:
                flush(carry=True)
            buf.append((block.page, piece))
    flush(carry=False)
    return chunks


if __name__ == "__main__":
    from pathlib import Path

    from socraticrag.ingest.pdf import parse_pdf

    for c in chunk_document(parse_pdf(Path("tests/fixtures/sample.pdf"))):
        print(f"[{c.ordinal}] p{c.page_start}-{c.page_end} {c.section!r}: {c.text[:60]}...")
