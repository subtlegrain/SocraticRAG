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
from socraticrag.deps import AppError, Settings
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


def run(
    embedder: str, k: int, media: bool = True, fastembed_model: str | None = None
) -> dict[tuple[str, str], Scores]:
    """Ingest fixtures and score both retrieval modes.

    Args:
        embedder: Embedding provider name.
        k: Cut-off rank.
        media: Extract figure, table and equation chunks.
        fastembed_model: Override the local embedding model.

    Returns:
        Scores keyed by (mode, paper), plus (mode, "all").
    """
    rows = load_dataset()
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            data_dir=Path(tmp),
            llm_provider="fake",
            embedding_provider=embedder,  # type: ignore[arg-type]
            extract_media=media,
            **({"fastembed_model": fastembed_model} if fastembed_model else {}),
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
            results: dict[tuple[str, str], Scores] = {}
            modes: tuple[Literal["dense", "hybrid"], ...] = ("dense", "hybrid")
            for mode in modes:
                retriever = Retriever(c.db, c.store, c.embedder, mode)
                ranked = [
                    [ch.page_start for ch in retriever.retrieve(paper_ids[str(r["paper"])], q, k)]
                    for r in rows
                    if (q := str(r["question"]))
                ]
                results[(mode, "all")] = score(ranked, expected)
                for name in paper_ids:
                    idx = [i for i, r in enumerate(rows) if r["paper"] == name]
                    results[(mode, name)] = score(
                        [ranked[i] for i in idx], [expected[i] for i in idx]
                    )
            return results
        finally:
            c.close()


def main() -> None:
    """CLI entry point: print a Markdown results table."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", default="hash", choices=["hash", "fastembed", "gemini"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-media", action="store_true", help="Text chunks only")
    parser.add_argument("--fastembed-model", default=None)
    args = parser.parse_args()
    results = run(args.embedder, args.k, not args.no_media, args.fastembed_model)
    name = args.fastembed_model or args.embedder
    media = "off" if args.no_media else "on"
    print(f"| embedder | media | mode | paper | hit@{args.k} | MRR | n |")
    print("|---|---|---|---|---|---|---|")
    for (mode, paper), s in results.items():
        print(f"| {name} | {media} | {mode} | {paper} | {s.hit_rate:.3f} | {s.mrr:.3f} | {s.n} |")


if __name__ == "__main__":
    try:
        main()
    except AppError as err:  # expected failures (quota, missing key): one clear line
        raise SystemExit(f"error: {err.message}") from None
