"""Visual aids attached to tutor messages.

Four kinds, each a plain JSON-able dict so it survives checkpointing and goes
straight to any frontend:

- `figure`: the paper's own figure or table crop (`image_url`), the most
  trustworthy visual, shown whenever one is relevant.
- `chart`: a Plotly spec built deterministically from a table's numeric
  columns (no LLM, so numbers are never invented).
- `equation`: KaTeX step-by-step breakdown of an equation chunk.
- `mermaid`: a generated flow/architecture diagram for explanations,
  validated against a small allow-list of diagram types.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from pydantic import BaseModel, Field
from sqlalchemy import select

from socraticrag.container import Container
from socraticrag.db import Chunk
from socraticrag.deps import AppError
from socraticrag.retrieval.retriever import RetrievedChunk, Retriever

logger = logging.getLogger(__name__)

Attachment = dict[str, Any]
MEDIA_KINDS = ["figure", "table", "equation"]
_NUMBER = re.compile(r"^[-+]?\$?\s*\d[\d,]*(\.\d+)?\s*%?$")
_MERMAID_START = re.compile(
    r"^(flowchart|graph)\s+(TD|TB|LR|RL|BT)\b|^(sequenceDiagram|classDiagram|stateDiagram-v2|mindmap)\b"
)


class EquationStep(BaseModel):
    """One step of an equation walkthrough."""

    latex: str = Field(description="LaTeX for this step, no $ delimiters.")
    explanation: str = Field(description="What this step means, one sentence.")


class EquationSteps(BaseModel):
    """Step-by-step breakdown of an equation."""

    steps: list[EquationStep]


class DiagramOut(BaseModel):
    """Optional Mermaid diagram."""

    mermaid: str | None = Field(
        default=None,
        description="Mermaid source (flowchart TD/LR or sequenceDiagram), or null if a diagram "
        "would not help.",
    )
    title: str = ""


def image_url(paper_id: str, chunk_id: str) -> str:
    """API path of a chunk's rendered crop."""
    return f"/papers/{paper_id}/chunks/{chunk_id}/image"


def _to_number(cell: str) -> float | None:
    cell = cell.strip()
    if not _NUMBER.match(cell):
        return None
    return float(re.sub(r"[^\d.\-+]", "", cell))


def table_chart(rows: list[list[str]], title: str | None = None) -> Attachment | None:
    """Build a grouped bar chart from a table's numeric columns.

    The first column gives the x categories; every other column whose body
    cells are all numeric becomes a series.

    Args:
        rows: Header row then body rows.
        title: Chart title (usually the table caption).

    Returns:
        A `chart` attachment with a Plotly spec, or None if nothing is numeric.
    """
    if len(rows) < 3 or len(rows[0]) < 2:
        return None
    header, *body = rows
    body = [r for r in body if len(r) == len(header)]
    series = []
    for col in range(1, len(header)):
        values = [_to_number(r[col]) for r in body]
        if body and all(v is not None for v in values):
            series.append(
                {"type": "bar", "name": header[col], "x": [r[0] for r in body], "y": values}
            )
    if not series:
        return None
    return {
        "type": "chart",
        "title": title or "",
        "spec": {"data": series, "layout": {"title": {"text": title or ""}, "barmode": "group"}},
    }


def valid_mermaid(source: str) -> bool:
    """Cheap syntactic check that `source` is an allowed Mermaid diagram.

    Args:
        source: Mermaid text.

    Returns:
        Whether it starts with an allowed diagram type, is not too long, and contains no
        HTML/script (Mermaid labels are rendered as HTML in browsers).
    """
    text = source.strip()
    return (
        bool(_MERMAID_START.match(text))
        and len(text) <= 3000
        and "<" not in text
        and "click " not in text
    )


class VisualBuilder:
    """Chooses and builds attachments for a tutor message."""

    def __init__(self, c: Container) -> None:
        """Bind to app services.

        Args:
            c: App services.
        """
        self.c = c
        self.retriever = Retriever(c.db, c.store, c.embedder, c.settings.retrieval_mode)

    def media_for(self, paper_id: str, query: str, source_ids: list[str]) -> list[RetrievedChunk]:
        """Media chunks among the question's sources, else the best-matching ones.

        Args:
            paper_id: Paper.
            query: Concept or question text.
            source_ids: Chunk ids the question was generated from.

        Returns:
            Up to two media chunks.
        """
        with self.c.db.session() as s:
            rows = list(
                s.scalars(
                    select(Chunk).where(Chunk.id.in_(source_ids), Chunk.kind.in_(MEDIA_KINDS))
                )
            )
        own = [
            RetrievedChunk(r.id, r.kind, r.section, r.page_start, r.page_end, r.text, 1.0, r.extra)
            for r in rows
        ]
        if own:
            return own[:2]
        try:
            return self.retriever.retrieve(paper_id, query, k=2, kinds=MEDIA_KINDS)
        except AppError as exc:
            logger.warning("media lookup failed: %s", exc.message)
            return []

    def figures(self, paper_id: str, media: list[RetrievedChunk]) -> list[Attachment]:
        """Figure/table crops plus charts for numeric tables."""
        out: list[Attachment] = []
        for m in media:
            if m.kind in ("figure", "table") and m.extra.get("image"):
                out.append(
                    {
                        "type": "figure",
                        "image_url": image_url(paper_id, m.id),
                        "caption": m.extra.get("caption") or "",
                        "page": m.page_start,
                    }
                )
            rows = m.extra.get("rows")
            if m.kind == "table" and isinstance(rows, list) and rows:
                caption = m.extra.get("caption")
                cells = [[str(cell) for cell in row] for row in rows if isinstance(row, list)]
                if chart := table_chart(cells, caption if isinstance(caption, str) else None):
                    out.append(chart)
        return out

    def equations(self, media: list[RetrievedChunk]) -> list[Attachment]:
        """KaTeX step-by-step breakdowns of equation chunks."""
        out: list[Attachment] = []
        for m in (m for m in media if m.kind == "equation"):
            latex = str(m.extra.get("latex") or "")
            try:
                steps = self.c.fast_llm.generate_structured(
                    f"Break this equation into 2-4 steps a student can follow.\n"
                    f"LaTeX: {latex}\nAs extracted: {m.text[:600]}",
                    EquationSteps,
                    system="You explain equations step by step. Output valid KaTeX.",
                )
            except AppError as exc:
                logger.warning("equation steps failed: %s", exc.message)
                steps = EquationSteps(steps=[])
            out.append(
                {
                    "type": "equation",
                    "latex": latex,
                    "page": m.page_start,
                    "steps": [s.model_dump() for s in steps.steps],
                }
            )
        return out

    def diagram(self, prompt_context: str) -> list[Attachment]:
        """A validated Mermaid diagram, or nothing."""
        try:
            out = self.c.fast_llm.generate_structured(
                f"{prompt_context}\n\nIf a small diagram of the process or architecture would "
                "help the student, write it in Mermaid (max 12 nodes, plain-text labels).",
                DiagramOut,
                system="You draw minimal, correct Mermaid diagrams grounded in the sources.",
            )
        except AppError as exc:
            logger.warning("diagram failed: %s", exc.message)
            return []
        if out.mermaid and valid_mermaid(out.mermaid):
            return [{"type": "mermaid", "source": out.mermaid.strip(), "title": out.title}]
        return []


if __name__ == "__main__":
    print(
        table_chart([["Model", "BLEU", "Params"], ["Base", "27.3", "65M"], ["Big", "28.4", "213M"]])
    )
    print(valid_mermaid("flowchart LR\n  Q-->Attention"), valid_mermaid("<script>"))
