"""Ingestion pipeline: PDF on disk -> chunks in SQLite -> vectors in Qdrant.

The paper row moves pending -> processing -> ready (or failed with a reason).
Re-running ingestion replaces the paper's chunks and points, so retries are safe.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from pathlib import Path

from sqlalchemy import delete, update

from socraticrag.container import Container
from socraticrag.db import Chunk, Paper, PaperStatus
from socraticrag.deps import AppError, NotFoundError
from socraticrag.ingest.chunking import chunk_document
from socraticrag.ingest.language import detect_language, repair_garbled_pages
from socraticrag.ingest.media import MediaResult, describe, extract_media, media_text
from socraticrag.ingest.pdf import parse_pdf
from socraticrag.retrieval.store import IndexedChunk

logger = logging.getLogger(__name__)


class _Timer:
    """Per-stage wall-clock timings for the ingestion log line."""

    def __init__(self) -> None:
        self._last = time.perf_counter()
        self.stages: list[tuple[str, float]] = []

    def mark(self, stage: str) -> None:
        now = time.perf_counter()
        self.stages.append((stage, now - self._last))
        self._last = now

    def __str__(self) -> str:
        total = sum(t for _, t in self.stages)
        return f"{total:.1f}s (" + ", ".join(f"{s} {t:.1f}s" for s, t in self.stages) + ")"


def embedding_text(title: str | None, chunk: Chunk) -> str:
    """Prefix a chunk with its document and section ("contextual chunk header").

    Short chunks embed far better when they carry where they come from.

    Args:
        title: Paper title.
        chunk: Chunk row.

    Returns:
        Text to embed and keyword-index.
    """
    header = " > ".join(p for p in (title, chunk.section) if p)
    return f"{header}\n{chunk.text}" if header else chunk.text


def _set_status(c: Container, paper_id: str, status: PaperStatus, error: str | None = None) -> None:
    with c.db.session() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise NotFoundError(f"Paper {paper_id} not found")
        paper.status = status
        paper.error = error


def _section_at(rows: list[Chunk], page: int) -> str | None:
    """Section of the last text chunk starting on or before `page`."""
    before = [r.section for r in rows if r.page_start <= page and r.section]
    return before[-1] if before else None


def recover_interrupted(c: Container) -> int:
    """Mark papers left pending/processing by a previous process as failed.

    Background ingestion does not survive a restart; without this, such papers
    would stay stuck and block re-uploading the same file (dedupe by hash).

    Args:
        c: App services.

    Returns:
        Number of papers marked failed.
    """
    with c.db.session() as session:
        result = session.execute(
            update(Paper)
            .where(Paper.status.in_([PaperStatus.PENDING, PaperStatus.PROCESSING]))
            .values(status=PaperStatus.FAILED, error="Ingestion interrupted; upload again to retry")
        )
        session.execute(
            update(Paper)
            .where(Paper.questions_status == PaperStatus.PROCESSING)
            .values(questions_status=PaperStatus.FAILED)
        )
    return int(getattr(result, "rowcount", 0) or 0)


def ingest_paper(c: Container, paper_id: str) -> None:
    """Parse, chunk, embed and index one uploaded paper.

    Failures are recorded on the paper row (status `failed`) and re-raised.

    Args:
        c: App services.
        paper_id: Paper to ingest.

    Raises:
        AppError: Parsing, embedding or indexing failed.
    """
    _set_status(c, paper_id, PaperStatus.PROCESSING)
    try:
        _ingest(c, paper_id)
    except AppError as exc:
        logger.warning("ingestion failed for %s: %s", paper_id, exc.message)
        _set_status(c, paper_id, PaperStatus.FAILED, exc.message)
        raise
    except Exception:
        _set_status(c, paper_id, PaperStatus.FAILED, "Unexpected ingestion error")
        raise
    _set_status(c, paper_id, PaperStatus.READY)


def _ingest(c: Container, paper_id: str) -> None:
    with c.db.session() as session:
        paper = session.get(Paper, paper_id)
        if paper is None:
            raise NotFoundError(f"Paper {paper_id} not found")
        path = Path(paper.file_path)

    timer = _Timer()
    parsed = parse_pdf(path)
    timer.mark("parse")
    if c.settings.ocr_fallback:
        parsed = repair_garbled_pages(path, parsed, c.fast_llm)
    language = detect_language(" ".join(b.text for b in parsed.blocks)[:8000])
    media = MediaResult(items=[], consumed=set())
    if c.settings.extract_media:
        media = extract_media(
            path,
            parsed.blocks,
            parsed.body_size,
            c.settings.assets_dir / paper_id,
            max_equations=c.settings.max_equations,
        )
        timer.mark("locate_media")
        describe(media.items, c.fast_llm, max_calls=c.settings.max_media_descriptions)
        timer.mark("describe_media")
        parsed = replace(parsed, blocks=[b for b in parsed.blocks if b not in media.consumed])
    text_chunks = chunk_document(parsed, c.settings.chunk_max_chars)
    rows = [
        Chunk(
            paper_id=paper_id,
            ordinal=tc.ordinal,
            kind=tc.kind,
            section=tc.section,
            page_start=tc.page_start,
            page_end=tc.page_end,
            text=tc.text,
        )
        for tc in text_chunks
    ]
    rows += [
        Chunk(
            paper_id=paper_id,
            ordinal=len(rows) + i,
            kind=item.kind,
            section=_section_at(rows, item.page),
            page_start=item.page,
            page_end=item.page,
            text=media_text(item),
            extra={
                "image": Path(item.image_path).name if item.image_path else None,
                "caption": item.caption,
                "rows": item.rows,
                "latex": item.latex,
            },
        )
        for i, item in enumerate(media.items)
    ]
    title = parsed.title
    # The bibliography is kept in SQLite but not embedded or searched.
    indexable = [row for row in rows if row.kind != "references"]
    texts = [embedding_text(title, row) for row in indexable]
    vectors = c.embedder.embed_documents(texts)
    timer.mark("embed")

    c.store.delete_paper(paper_id)
    with c.db.session() as session:
        session.execute(delete(Chunk).where(Chunk.paper_id == paper_id))
        session.add_all(rows)
        paper = session.get(Paper, paper_id)
        if paper is None:  # deleted while we were parsing
            raise NotFoundError(f"Paper {paper_id} was deleted during ingestion")
        paper.title = paper.title or title
        paper.num_pages = parsed.num_pages
        paper.language = language
    c.store.upsert(
        [
            IndexedChunk(
                id=row.id,
                paper_id=paper_id,
                text=text,
                dense=vec,
                payload={"kind": row.kind, "page": row.page_start, "section": row.section},
            )
            for row, text, vec in zip(indexable, texts, vectors, strict=True)
        ]
    )
    timer.mark("store")
    logger.info("ingested %s: %d chunks in %s", paper_id, len(rows), timer)
