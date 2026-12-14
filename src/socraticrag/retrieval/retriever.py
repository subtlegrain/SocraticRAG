"""Query-time retrieval: embed, search Qdrant, join chunk rows from SQLite."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select

from socraticrag.db import Chunk, Database
from socraticrag.llm.base import Embedder
from socraticrag.retrieval.store import VectorStore


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk with its retrieval score.

    Attributes:
        id: Chunk id.
        kind: `text`, `figure`, `table` or `equation`.
        section: Section heading.
        page_start: First page.
        page_end: Last page.
        text: Chunk text (description for figures/tables).
        score: Retrieval score, higher is better.
        extra: Kind-specific data (image path, table rows, LaTeX).
    """

    id: str
    kind: str
    section: str | None
    page_start: int
    page_end: int
    text: str
    score: float
    extra: dict[str, object]


class Retriever:
    """Finds the chunks of one paper most relevant to a query."""

    def __init__(
        self,
        db: Database,
        store: VectorStore,
        embedder: Embedder,
        mode: Literal["hybrid", "dense"] = "hybrid",
    ) -> None:
        """Wire dependencies.

        Args:
            db: Chunk metadata source.
            store: Vector index.
            embedder: Query embedder (must match the indexed one).
            mode: `hybrid` or `dense`.
        """
        self.db = db
        self.store = store
        self.embedder = embedder
        self.mode = mode

    def retrieve(
        self, paper_id: str, query: str, k: int = 5, kinds: list[str] | None = None
    ) -> list[RetrievedChunk]:
        """Return up to `k` chunks, best first.

        Args:
            paper_id: Paper to search.
            query: Natural-language query.
            k: Number of chunks.
            kinds: Optional chunk-kind filter.

        Returns:
            Retrieved chunks; empty if nothing matches.
        """
        hits = self.store.search(
            paper_id=paper_id,
            query_text=query,
            query_dense=self.embedder.embed_query(query),
            limit=k,
            mode=self.mode,
            kinds=kinds,
        )
        if not hits:
            return []
        with self.db.session() as session:
            rows = {
                c.id: c
                for c in session.scalars(
                    select(Chunk).where(Chunk.id.in_([h.chunk_id for h in hits]))
                )
            }
        return [
            RetrievedChunk(
                id=row.id,
                kind=row.kind,
                section=row.section,
                page_start=row.page_start,
                page_end=row.page_end,
                text=row.text,
                score=hit.score,
                extra=dict(row.extra or {}),
            )
            for hit in hits
            if (row := rows.get(hit.chunk_id)) is not None
        ]
