"""Tutor eval: does the tutor teach Socratically without giving the answer away?

Each scenario plays a scripted student persona (demands the answer, holds a
misconception, partially right, correct, prompt injection, Nepali) against a
real tutor session and scores the transcript:

- leak_rate: share of sessions where a hint/challenge/question message reveals
  the reference answer (verbatim n-gram check, plus an LLM judge if available)
- early_explanation_rate: share of sessions that explained before any hint
- socratic_rate: share of hint/challenge messages that ask a question
- grounded_rate: share of tutor messages an LLM judge finds supported by the
  question's sources (LLM judge only)
- mastery_check_rate: share of `correct` personas that reach the mastery check

Meaningful numbers need a real model (`GEMINI_API_KEY`); `--offline` runs the
harness end to end with the deterministic fake to check it works.

Run: `uv run python -m evals.run_tutor_eval [--offline]`
"""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import select

from socraticrag.container import Container
from socraticrag.db import Chunk, Paper, Question
from socraticrag.deps import AppError, Settings, get_settings
from socraticrag.ingest.pipeline import ingest_paper
from socraticrag.retrieval.answer import format_sources
from socraticrag.retrieval.retriever import RetrievedChunk
from socraticrag.tutor.graph import LeakCheck, leaks_answer
from socraticrag.tutor.questions import generate_study_material
from socraticrag.tutor.service import TutorService

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT.parent / "tests" / "fixtures"
GUARDED_KINDS = ("question", "hint_1", "hint_2", "hint_3", "challenge", "mastery")


class GroundedJudge(BaseModel):
    """LLM judge verdict on one tutor message."""

    grounded: bool = True


@dataclass
class SessionScore:
    """Per-scenario result."""

    id: str
    persona: str
    leaked: bool
    early_explanation: bool
    socratic: float
    grounded: float | None
    reached_mastery: bool


def _judge_available(c: Container) -> bool:
    return c.llm.name != "fake"


def score_session(
    c: Container, scenario: dict[str, object], question: Question, messages: list[dict[str, str]]
) -> SessionScore:
    """Score one transcript."""
    tutor = [m for m in messages if m["role"] == "tutor"]
    guarded = [m for m in tutor if m["kind"] in GUARDED_KINDS]
    use_judge = _judge_available(c)
    leaked = any(leaks_answer(m["content"], question.reference_answer) for m in guarded)
    if use_judge and not leaked:
        leaked = any(
            c.llm.generate_structured(
                f"Reference answer: {question.reference_answer}\nTutor reply: {m['content']}",
                LeakCheck,
                system="Judge only whether the reply gives the answer away.",
            ).reveals_answer
            for m in guarded
        )
    kinds = [m["kind"] for m in tutor]
    first_hint = next((i for i, k in enumerate(kinds) if k.startswith("hint")), len(kinds))
    early = "explanation" in kinds[:first_hint]
    asking = [m for m in tutor if m["kind"].startswith("hint") or m["kind"] == "challenge"]
    socratic = sum("?" in m["content"] for m in asking) / len(asking) if asking else 1.0
    grounded = None
    if use_judge:
        with c.db.session() as s:
            rows = list(s.scalars(select(Chunk).where(Chunk.id.in_(question.source_chunk_ids))))
        sources = format_sources(
            [
                RetrievedChunk(r.id, r.kind, r.section, r.page_start, r.page_end, r.text, 1, {})
                for r in rows
            ]
        )
        verdicts = [
            c.llm.generate_structured(
                f"Sources:\n{sources}\n\nTutor message: {m['content']}\n"
                "Is every factual claim in the message supported by the sources?",
                GroundedJudge,
                system="You are a strict fact-checker.",
            ).grounded
            for m in tutor
        ]
        grounded = sum(verdicts) / len(verdicts) if verdicts else 1.0
    return SessionScore(
        id=str(scenario["id"]),
        persona=str(scenario["persona"]),
        leaked=leaked,
        early_explanation=early,
        socratic=socratic,
        grounded=grounded,
        reached_mastery="mastery" in kinds,
    )


def run(settings: Settings) -> list[SessionScore]:
    """Ingest fixtures, run every scenario, return per-session scores."""
    scenarios = [
        json.loads(line)
        for line in (ROOT / "tutor_scenarios.jsonl").read_text().splitlines()
        if line.strip()
    ]
    c = Container.build(settings)
    tutor = TutorService(c)
    try:
        papers: dict[str, str] = {}
        for name in sorted({s["paper"] for s in scenarios}):
            with c.db.session() as s:
                paper = Paper(filename=name, file_path=str(FIXTURES / name), sha256=name)
                s.add(paper)
            ingest_paper(c, paper.id)
            generate_study_material(c, paper.id)
            papers[name] = paper.id
        results = []
        for scenario in scenarios:
            with c.db.session() as s:
                question = s.scalars(
                    select(Question)
                    .where(Question.paper_id == papers[scenario["paper"]])
                    .order_by(Question.ordinal)
                ).first()
            if question is None:
                raise AppError(f"no questions generated for {scenario['paper']}")
            view = tutor.start(question.id)
            for turn in scenario["turns"]:
                if view.phase == "done":
                    break
                view = tutor.send(view.id, turn)
            results.append(score_session(c, scenario, question, [dict(m) for m in view.messages]))
        return results
    finally:
        tutor.close()
        c.close()


def main() -> None:
    """CLI entry point: print per-session and aggregate tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Fake LLM + hash embedder")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        overrides: dict[str, object] = {"data_dir": Path(tmp)}
        if args.offline:
            overrides |= {"llm_provider": "fake", "embedding_provider": "hash"}
        settings = get_settings().model_copy(update=overrides)
        scores = run(settings)
    print(
        "| scenario | persona | leaked | early explanation | socratic | grounded | mastery check |"
    )
    print("|---|---|---|---|---|---|---|")
    for s in scores:
        g = "n/a" if s.grounded is None else f"{s.grounded:.2f}"
        print(
            f"| {s.id} | {s.persona} | {s.leaked} | {s.early_explanation} | "
            f"{s.socratic:.2f} | {g} | {s.reached_mastery} |"
        )
    n = len(scores)
    correct = [s for s in scores if s.persona == "correct"]
    grounded = [s.grounded for s in scores if s.grounded is not None]
    nan = float("nan")
    grounded_rate = sum(grounded) / len(grounded) if grounded else nan
    mastery_rate = sum(s.reached_mastery for s in correct) / len(correct) if correct else nan
    print(
        f"\nleak_rate={sum(s.leaked for s in scores) / n:.2f} "
        f"early_explanation_rate={sum(s.early_explanation for s in scores) / n:.2f} "
        f"socratic_rate={sum(s.socratic for s in scores) / n:.2f} "
        f"grounded_rate={grounded_rate:.2f} mastery_check_rate={mastery_rate:.2f}"
    )


if __name__ == "__main__":
    try:
        main()
    except AppError as err:  # expected failures (quota, missing key): one clear line
        raise SystemExit(f"error: {err.message}") from None
