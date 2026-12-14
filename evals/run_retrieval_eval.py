"""Retrieval eval: hit rate@k and MRR on hand-labelled questions.

Ingests each fixture paper into a throwaway data dir with the configured
embedder, then scores dense-only and hybrid retrieval. A hit means any of the
top-k chunks overlaps an expected page.

Run: `uv run python -m evals.run_retrieval_eval [--embedder hash|fastembed|gemini] [--k 5]`
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from socraticrag.container import Container
from socraticrag.db import Paper
from socraticrag.deps import Settings
from socraticrag.ingest.pipeline import ingest_paper
from socraticrag.retrieval.retriever import Retriever

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT.parent / "tests" / "fixtures"
DATASET = ROOT / "retrieval_qa.jsonl"


@dataclass(frozen=True)
class Scores:
    """Aggregate retrieval quality.

    Attributes:
        hit_rate: Share of questions with a relevant chunk in the top k.
        mrr: Mean reciprocal rank of the first relevant chunk.
        n: Number of questions.
    """

    hit_rate: float
    mrr: float
    n: int


def load_dataset(path: Path = DATASET) -> list[dict[str, object]]:
    """Read the JSONL eval set."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def score(ranked_pages: list[list[int]], expected: list[set[int]]) -> Scores:
    """Compute hit rate and MRR from ranked page lists.

    Args:
        ranked_pages: Per question, the pages of retrieved chunks in rank order.
        expected: Per question, the acceptable pages.

    Returns:
        Aggregate scores.
    """
    ranks = [
        next((i for i, page in enumerate(pages, 1) if page in want), None)
        for pages, want in zip(ranked_pages, expected, strict=True)
    ]
    n = len(ranks)
    return Scores(
        hit_rate=sum(r is not None for r in ranks) / n,
        mrr=sum(1 / r for r in ranks if r is not None) / n,
        n=n,
    )


def run(embedder: str, k: int, media: bool = True) -> dict[str, Scores]:
    """Ingest fixtures and score both retrieval modes.

    Args:
        embedder: Embedding provider name.
        k: Cut-off rank.
        media: Extract figure, table and equation chunks.

    Returns:
        Scores keyed by mode.
    """
    rows = load_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            llm_provider="fake",
            embedding_provider=embedder,  # type: ignore[arg-type]
            extract_media=media,
        )
        c = Container.build(settings)
        try:
            paper_ids: dict[str, str] = {}
            for name in sorted({str(r["paper"]) for r in rows}):
                src = FIXTURES / name
                with c.db.session() as s:
                    paper = Paper(filename=name, file_path=str(src), sha256=name)
                    s.add(paper)
                ingest_paper(c, paper.id)
                paper_ids[name] = paper.id
            expected = [set(map(int, r["expected_pages"])) for r in rows]  # type: ignore[call-overload]
            results: dict[str, Scores] = {}
            modes: tuple[Literal["dense", "hybrid"], ...] = ("dense", "hybrid")
            for mode in modes:
                retriever = Retriever(c.db, c.store, c.embedder, mode)
                ranked = [
                    [ch.page_start for ch in retriever.retrieve(paper_ids[str(r["paper"])], q, k)]
                    for r in rows
                    if (q := str(r["question"]))
                ]
                results[mode] = score(ranked, expected)
            return results
        finally:
            c.close()


def main() -> None:
    """CLI entry point: print a Markdown results table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default="hash", choices=["hash", "fastembed", "gemini"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-media", action="store_true", help="Text chunks only")
    args = parser.parse_args()
    results = run(args.embedder, args.k, media=not args.no_media)
    media = "off" if args.no_media else "on"
    print(f"| embedder | media | mode | hit@{args.k} | MRR | n |\n|---|---|---|---|---|---|")
    for mode, s in results.items():
        print(f"| {args.embedder} | {media} | {mode} | {s.hit_rate:.3f} | {s.mrr:.3f} | {s.n} |")


if __name__ == "__main__":
    main()
