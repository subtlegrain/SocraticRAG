"""Parsing benchmark on real arXiv papers (local only, no LLM calls).

Downloads the corpus in `parse_corpus.txt` into `data/corpus/` (politely,
once) and measures what breaks retrieval and teaching on real layouts:

- title_ok: the detected title is not the arXiv side stamp or a filename
- stamp_leaks: arXiv side-stamp strings left in chunk text
- sections: distinct section headings found
- hyphen_breaks: words broken by a line-end hyphen ("repre- sentation")
- interleaved_pages: two-column pages whose text alternates between columns
- ref_chunks: bibliography text in indexed chunks
- equations / figures / tables: media items detected
- seconds: parse + media + chunk time

Run: `uv run python -m evals.run_parse_benchmark [--limit N]`
"""

from __future__ import annotations

import argparse
import re
import tempfile
import time
import urllib.request
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pymupdf

from socraticrag.deps import AppError
from socraticrag.ingest.chunking import chunk_document
from socraticrag.ingest.media import extract_media
from socraticrag.ingest.pdf import ParsedDocument, parse_pdf

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT.parent / "data" / "corpus"
STAMP = re.compile(r"arXiv:\d{4}\.\d{4,5}(v\d+)?")
HYPHEN_BREAK = re.compile(r"[a-z]- [a-z]")
REFS = re.compile(r"^(\d+\.?\s*)?(references|bibliography)$", re.IGNORECASE)


@dataclass
class Row:
    """Benchmark result for one paper."""

    paper: str
    pages: int
    title_ok: bool
    stamp_leaks: int
    sections: int
    hyphen_breaks: int
    interleaved_pages: int
    ref_chunks: int
    equations: int
    figures: int
    tables: int
    seconds: float


def corpus_ids(path: Path = ROOT / "parse_corpus.txt") -> list[str]:
    """Paper ids from the corpus file (comments and notes ignored)."""
    return [
        line.split()[0]
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]


def fetch(arxiv_id: str) -> Path:
    """Download a paper once (arXiv asks for at most one request every 3 s)."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    target = CORPUS_DIR / f"{arxiv_id}.pdf"
    if not target.exists():
        request = urllib.request.Request(
            f"https://arxiv.org/pdf/{arxiv_id}", headers={"User-Agent": "socraticrag-benchmark/0.1"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:  # noqa: S310 (fixed host)
            target.write_bytes(response.read())
        time.sleep(3)
    return target


def interleaved_pages(doc: ParsedDocument, page_width: float) -> int:
    """Pages where, between full-width separators, text returns to a column it left.

    Correct two-column order reads L...L R...R within each band (one switch);
    any band with more than one switch is interleaved.
    """
    mid = page_width / 2
    count = 0
    for page in sorted({b.page for b in doc.blocks}):
        seq = "".join(
            "L" if b.bbox[2] <= mid + 12 else "R" if b.bbox[0] >= mid - 12 else "F"
            for b in doc.blocks
            if b.page == page and len(b.text) > 40
        )
        bands = [band for band in seq.split("F") if band]
        count += any(len(re.findall(r"LR|RL", band)) > 1 for band in bands)
    return count


def _page_width(path: Path) -> float:
    doc: Any = pymupdf.open(path)
    with doc:
        return float(doc[0].rect.width)


def measure(path: Path) -> Row:
    """Parse one paper and compute its metrics."""
    start = time.perf_counter()
    doc = parse_pdf(path)
    with tempfile.TemporaryDirectory() as tmp:
        media = extract_media(path, doc.blocks, doc.body_size, Path(tmp))
    kept = replace(doc, blocks=[b for b in doc.blocks if b not in media.consumed])
    chunks = chunk_document(kept)
    indexed = [c for c in chunks if c.kind == "text"]
    text = " ".join(c.text for c in indexed)
    kinds = [i.kind for i in media.items]
    title = doc.title or ""
    return Row(
        paper=path.stem,
        pages=doc.num_pages,
        title_ok=bool(title) and not STAMP.search(title) and len(title) > 10,
        stamp_leaks=len(STAMP.findall(text)),
        sections=len({c.section for c in chunks if c.section}),
        hyphen_breaks=len(HYPHEN_BREAK.findall(text)),
        interleaved_pages=interleaved_pages(doc, _page_width(path)),
        ref_chunks=sum(1 for c in indexed if c.section and REFS.match(c.section.strip())),
        equations=kinds.count("equation"),
        figures=kinds.count("figure"),
        tables=kinds.count("table"),
        seconds=time.perf_counter() - start,
    )


def main() -> None:
    """Print per-paper rows and totals as Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    ids = corpus_ids()[: args.limit or None]
    rows: list[Row] = []
    for arxiv_id in ids:
        try:
            rows.append(measure(fetch(arxiv_id)))
        except (AppError, OSError) as exc:
            print(f"skip {arxiv_id}: {exc}")
    cols = list(Row.__dataclass_fields__)
    print("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols))
    for r in rows:
        print(
            "| "
            + " | ".join(f"{v:.1f}" if isinstance(v, float) else str(v) for v in vars(r).values())
            + " |"
        )
    n = len(rows)
    print(
        f"\npapers={n} title_ok={sum(r.title_ok for r in rows)}/{n} "
        f"stamp_leaks={sum(r.stamp_leaks for r in rows)} "
        f"single_section_papers={sum(r.sections <= 2 for r in rows)} "
        f"hyphen_breaks={sum(r.hyphen_breaks for r in rows)} "
        f"interleaved_pages={sum(r.interleaved_pages for r in rows)} "
        f"ref_chunks={sum(r.ref_chunks for r in rows)} "
        f"equations={sum(r.equations for r in rows)} "
        f"seconds={sum(r.seconds for r in rows):.0f}"
    )


if __name__ == "__main__":
    main()
