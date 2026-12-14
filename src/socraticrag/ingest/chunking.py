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
_NUMBERED_HEADING = re.compile(r"^(\d{1,2}(\.\d{1,2})*\.?|[IVX]+\.)\s+\S")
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
        kind: `text`, or `references` for the bibliography (stored, not indexed).
    """

    ordinal: int
    section: str | None
    page_start: int
    page_end: int
    text: str
    kind: str = "text"


SECTION_NAMES = re.compile(
    r"^((\d+|[IVX]+|[A-Z])(\.\d+)*\.?\s+)?(abstract|introduction|background|related work|"
    r"preliminaries|method(s|ology)?|approach|model|experiments?|evaluation|results|discussion|"
    r"conclusions?|limitations|future work|acknowledge?ments?|references|bibliography|"
    r"appendix|supplementary material)\b.{0,60}$",
    re.IGNORECASE,
)
REFERENCES = re.compile(r"^((\d+|[IVX]+)\.?\s+)?(references|bibliography|works cited)$", re.I)
_TITLE_NUMBERED = re.compile(
    r"^(\d{1,2}(\.\d{1,2}){0,3}|[A-Z](\.\d{1,2}){1,3})\.?\s+[A-Z](?!.*[.!?]\s).*[^.!?,;:]$"
)


def _mostly_upper(text: str) -> bool:
    letters = [c for c in text if c.isalpha()]
    return len(letters) >= 4 and sum(c.isupper() for c in letters) >= 0.8 * len(letters)


def is_heading(block: TextBlock, body_size: float) -> bool:
    """Decide whether a block is a section heading.

    Typography first (larger or bold short lines), then the shapes that real
    papers use at body size: small-caps/ALL-CAPS headings (ICLR, many
    journals), numbered headings ("2.1 Model"), and standard section names.

    Args:
        block: Candidate block.
        body_size: Median body font size of the document.

    Returns:
        True for short lines that look like a heading, not a sentence.
    """
    text = block.text
    tokens = text.split()
    words = len(tokens)
    if len(text) > 120 or words > 14 or text[:1] in "•·-–*▪◦(" or text[:1].isdigit() and words == 1:
        return False
    # Table rows and figure labels: mostly numbers/symbols once a leading section number is dropped.
    body = tokens[1:] if _NUMBERED_HEADING.match(text) else tokens
    numeric = sum(1 for t in body if not any(c.isalpha() for c in t) or any(c.isdigit() for c in t))
    limit = 0.5 if body is not tokens else 0.3  # numbered headings may carry versions ("v1.1")
    if body and numeric / len(body) > limit:
        return False
    sentence_end = text.endswith((".", ",", ";", ":"))
    if sentence_end and not _NUMBERED_HEADING.match(text):
        return False
    if block.size >= body_size * 1.15 or (block.bold and words <= 12):
        return True
    if block.size < body_size * 0.85:  # captions, footnotes, figure labels
        return False
    if SECTION_NAMES.match(text) and words <= 8:
        return True
    if _mostly_upper(text) and (words >= 2 or SECTION_NAMES.match(text)) and not sentence_end:
        return True
    return bool(_TITLE_NUMBERED.match(text)) and words <= 10 and not sentence_end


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


def _accept_heading(blocks: list[TextBlock], i: int, body_size: float, in_refs: bool) -> bool:
    """Heading test with context.

    A heading must introduce prose (the next block on the page is a paragraph,
    or it is the last block of its page/column), which rejects runs of figure
    and table labels. Inside the bibliography only appendix-style headings end
    the reference list (bold author names are not headings).
    """
    block = blocks[i]
    if not is_heading(block, body_size):
        return False
    if in_refs:
        text = block.text.strip()
        # Reference entries ("A. Smith, B. Jones, ...") contain commas; appendix headings do not.
        if "," in text or len(text) > 80:
            return False
        appendix = re.match(r"^(appendix|supplementary|[A-H](\.\d+)*\.?\s+[A-Z])", text, re.I)
        return bool(appendix) or block.size >= body_size * 1.3
    following = blocks[i + 1] if i + 1 < len(blocks) else None
    if following is None or following.page != block.page:
        return True
    prose = following.text.rstrip().endswith((".", "?", "!", ":")) and any(
        w.islower() for w in following.text.split()
    )
    nested = is_heading(following, body_size) and _NUMBERED_HEADING.match(following.text)
    return len(following.text) >= 60 or prose or bool(nested)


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
    kind = "text"
    buf: list[tuple[int, str]] = []  # (page, paragraph piece)

    def flush(carry: bool) -> None:
        nonlocal buf
        if not buf:
            return
        text = " ".join(p for _, p in buf)
        pages = [p for p, _ in buf]
        chunks.append(TextChunk(len(chunks), section, min(pages), max(pages), text, kind))
        tail = _last_sentence(text) if carry else ""
        buf = [(buf[-1][0], tail)] if tail and tail != text else []

    blocks = _drop_furniture(doc.blocks, doc.num_pages)
    in_references = False
    for i, block in enumerate(blocks):
        if block.text == doc.title and block.page == 1:
            continue
        if _accept_heading(blocks, i, doc.body_size, in_references):
            flush(carry=False)
            section = block.text
            in_references = bool(REFERENCES.match(block.text.strip()))
            kind = "references" if in_references else "text"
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
