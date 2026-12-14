"""Eval harnesses: metric maths and an offline end-to-end run."""

from pathlib import Path

from evals.run_retrieval_eval import score
from evals.run_tutor_eval import run
from socraticrag.deps import Settings


def test_hit_rate_and_mrr() -> None:
    s = score([[3, 1, 2], [5, 6, 7], [2]], [{1}, {1}, {2}])
    assert s.hit_rate == 2 / 3
    assert s.mrr == (1 / 2 + 0 + 1) / 3


def test_tutor_eval_runs_offline(settings: Settings, tmp_path: Path) -> None:
    results = run(settings.model_copy(update={"data_dir": tmp_path / "eval"}))
    assert {r.persona for r in results} >= {"demands_answer", "correct", "injection"}
    assert all(not r.leaked for r in results)
