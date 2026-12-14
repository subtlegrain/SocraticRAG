"""Ingestion pipeline: PDF on disk -> chunks in SQLite -> vectors in Qdrant.

The paper row moves pending -> processing -> ready (or failed with a reason).
Re-running ingestion replaces the paper's chunks and points, so retries are safe.
"""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy import delete, update

from socraticrag.container import Container
from socraticrag.db import Chunk, Paper, PaperStatus
from socraticrag.deps import AppError, NotFoundError
from socraticrag.ingest.chunking import chunk_document
from socraticrag.ingest.pdf import parse_pdf
from socraticrag.retrieval.store import IndexedChunk

logger = logging.getLogger(__name__)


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

    parsed = parse_pdf(path)
    text_chunks = chunk_document(parsed, c.settings.chunk_max_chars)
    rows = [
        Chunk(
            paper_id=paper_id,
            ordinal=tc.ordinal,
            kind="text",
            section=tc.section,
            page_start=tc.page_start,
            page_end=tc.page_end,
            text=tc.text,
        )
        for tc in text_chunks
    ]
    title = parsed.title
    texts = [embedding_text(title, row) for row in rows]
    vectors = c.embedder.embed_documents(texts)

    c.store.delete_paper(paper_id)
    with c.db.session() as session:
        session.execute(delete(Chunk).where(Chunk.paper_id == paper_id))
        session.add_all(rows)
        paper = session.get(Paper, paper_id)
        if paper is None:  # deleted while we were parsing
            raise NotFoundError(f"Paper {paper_id} was deleted during ingestion")
        paper.title = paper.title or title
        paper.num_pages = parsed.num_pages
    c.store.upsert(
        [
            IndexedChunk(
                id=row.id,
                paper_id=paper_id,
                text=text,
                dense=vec,
                payload={"kind": row.kind, "page": row.page_start, "section": row.section},
            )
            for row, text, vec in zip(rows, texts, vectors, strict=True)
        ]
    )
    logger.info("ingested %s: %d chunks", paper_id, len(rows))
