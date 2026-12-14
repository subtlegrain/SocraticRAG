from fastapi.testclient import TestClient

from socraticrag.db import QuestionLevel
from socraticrag.llm.fake import FakeLLM
from socraticrag.tutor.questions import (
    ConceptOut,
    QuestionOut,
    StudyConceptOut,
    StudyPlanOut,
    clean_question,
    order_concepts,
)
from tests.conftest import upload_sample


def _c(name: str, *prereq: str) -> ConceptOut:
    return ConceptOut(name=name, summary=f"{name} summary", prerequisites=list(prereq))


def test_prerequisites_come_first_and_unknown_are_dropped() -> None:
    ordered = order_concepts([_c("Multi-head", "Attention"), _c("Attention", "Linear algebra")])
    assert [c.name for c in ordered] == ["Attention", "Multi-head"]
    assert ordered[0].prerequisites == []


def test_cycle_keeps_model_order() -> None:
    ordered = order_concepts([_c("A", "B"), _c("B", "A")])
    assert [c.name for c in ordered] == ["A", "B"]


def test_duplicate_concepts_are_merged() -> None:
    assert len(order_concepts([_c("Attention"), _c("attention ")])) == 1


def _q(level: QuestionLevel, sources: list[int]) -> QuestionOut:
    return QuestionOut(
        level=level,
        question=f"{level} q?",
        reference_answer="ref",
        key_points=["k"],
        sources=sources,
    )


def test_generation_drops_ungrounded_and_duplicate_levels(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.container.llm  # type: ignore[attr-defined]
    llm.push(
        StudyPlanOut(
            concepts=[
                StudyConceptOut(
                    name="Scaled dot-product attention",
                    summary="s",
                    questions=[
                        _q(QuestionLevel.CRITIQUE, [1]),
                        _q(QuestionLevel.RECALL, [999]),  # cites nothing given: dropped
                        _q(QuestionLevel.UNDERSTANDING, [2]),
                        _q(QuestionLevel.UNDERSTANDING, [1]),  # duplicate level: dropped
                    ],
                )
            ]
        )
    )
    paper_id = upload_sample(client)
    questions = client.get(f"/papers/{paper_id}/questions").json()
    assert [q["level"] for q in questions] == ["understanding", "critique"]
    assert all(q["pages"] for q in questions)
    assert "reference_answer" not in questions[0]

    only = client.get(f"/papers/{paper_id}/questions", params={"level": "critique"}).json()
    assert len(only) == 1


def test_regenerate_replaces_questions(client: TestClient) -> None:
    paper_id = upload_sample(client)
    before = {q["id"] for q in client.get(f"/papers/{paper_id}/questions").json()}
    assert client.post(f"/papers/{paper_id}/questions:regenerate").status_code == 202
    after = {q["id"] for q in client.get(f"/papers/{paper_id}/questions").json()}
    assert after and before.isdisjoint(after)


def test_question_wording_is_cleaned() -> None:
    assert clean_question("According to the provided sources, what is X?") == "What is X?"
    assert (
        clean_question("According to the guidelines in Source 1, what three elements matter?")
        == "What three elements matter?"
    )
    assert clean_question("What does the method in Source 2 assume?") == (
        "What does the method in the paper assume?"
    )
    assert clean_question("Why is scaling needed?") == "Why is scaling needed?"


def test_one_model_call_generates_all_questions(client: TestClient) -> None:
    llm: FakeLLM = client.app.state.container.llm  # type: ignore[attr-defined]
    upload_sample(client)
    study_calls = [p for p, system in llm.calls if system and "study material" in system]
    assert len(study_calls) == 1
    assert "<source id=" in study_calls[0]
