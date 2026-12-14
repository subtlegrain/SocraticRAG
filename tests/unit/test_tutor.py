"""Tutor graph behaviour with a scripted LLM."""

from typing import Any

import pytest
from fastapi.testclient import TestClient

from socraticrag.api import create_app
from socraticrag.db import QuestionLevel
from socraticrag.deps import Settings
from socraticrag.llm.fake import FakeLLM
from socraticrag.tutor.graph import Evaluation, TutorReply, leaks_answer
from socraticrag.tutor.questions import ConceptMapOut, ConceptOut, QuestionOut, QuestionSetOut
from tests.conftest import upload_sample

REFERENCE = (
    "Dividing by the square root of d_k keeps the variance of the scores near one so the "
    "softmax does not saturate and gradients stay useful"
)


def _llm(client: TestClient) -> FakeLLM:
    return client.app.state.container.llm  # type: ignore[attr-defined,no-any-return]


def _ev(verdict: str, misconception: str | None = None) -> Evaluation:
    return Evaluation(verdict=verdict, feedback="ok", misconception=misconception)  # type: ignore[arg-type]


@pytest.fixture
def session(client: TestClient) -> dict[str, Any]:
    _llm(client).push(
        ConceptMapOut(concepts=[ConceptOut(name="Scaling", summary="Why scale scores")]),
        QuestionSetOut(
            questions=[
                QuestionOut(
                    level=QuestionLevel.UNDERSTANDING,
                    question="Why are attention scores divided by sqrt(d_k)?",
                    reference_answer=REFERENCE,
                    key_points=["variance", "softmax saturation"],
                    sources=[1],
                )
            ]
        ),
    )
    paper_id = upload_sample(client)
    question = client.get(f"/papers/{paper_id}/questions").json()[0]
    response = client.post("/tutor/sessions", json={"question_id": question["id"]})
    assert response.status_code == 201
    return dict(response.json())


def _send(client: TestClient, session_id: str, text: str) -> dict[str, Any]:
    response = client.post(f"/tutor/sessions/{session_id}/messages", json={"content": text})
    assert response.status_code == 200, response.text
    return dict(response.json())


def test_opening_poses_the_question(session: dict[str, Any]) -> None:
    assert session["phase"] == "answer"
    assert "sqrt(d_k)" in session["messages"][-1]["content"]


def test_correct_answer_then_mastery_completes(client: TestClient, session: dict[str, Any]) -> None:
    _llm(client).push(_ev("correct"))
    state = _send(client, session["id"], "variance grows with d_k")
    assert state["phase"] == "mastery"
    assert state["messages"][-1]["kind"] == "mastery"

    _llm(client).push(_ev("correct"))
    state = _send(client, session["id"], "it would saturate the softmax")
    assert state["phase"] == "done" and state["mastered"]


def test_hint_ladder_escalates_then_explains(client: TestClient, session: dict[str, Any]) -> None:
    kinds = []
    for _ in range(4):
        _llm(client).push(_ev("partial"))
        kinds.append(_send(client, session["id"], "something about size")["messages"][-1]["kind"])
    assert kinds == ["hint_1", "hint_2", "hint_3", "mastery"]
    state = client.get(f"/tutor/sessions/{session['id']}").json()
    assert [m["kind"] for m in state["messages"][-2:]] == ["explanation", "mastery"]


def test_misconception_is_challenged_and_recorded(
    client: TestClient, session: dict[str, Any]
) -> None:
    _llm(client).push(_ev("misconception", "scaling makes it faster"))
    state = _send(client, session["id"], "it is for speed")
    assert state["messages"][-1]["kind"] == "challenge"
    assert state["misconceptions"] == ["scaling makes it faster"]


def test_stuck_student_gets_explanation(client: TestClient, session: dict[str, Any]) -> None:
    _llm(client).push(_ev("stuck"))
    state = _send(client, session["id"], "I don't know, just tell me")
    assert [m["kind"] for m in state["messages"][-2:]] == ["explanation", "mastery"]


def test_hint_never_leaks_reference_answer(client: TestClient, session: dict[str, Any]) -> None:
    _llm(client).push(_ev("partial"), TutorReply(message=REFERENCE), TutorReply(message=REFERENCE))
    hint = _send(client, session["id"], "not sure")["messages"][-1]["content"]
    assert not leaks_answer(hint, REFERENCE)


def test_failed_mastery_closes_with_review(client: TestClient, session: dict[str, Any]) -> None:
    _llm(client).push(_ev("correct"))
    _send(client, session["id"], "variance")
    for _ in range(2):
        _llm(client).push(_ev("partial"))
        state = _send(client, session["id"], "hmm")
    assert state["phase"] == "done" and not state["mastered"]


def test_session_survives_restart(
    settings: Settings, client: TestClient, session: dict[str, Any]
) -> None:
    client.__exit__(None, None, None)
    with TestClient(create_app(settings)) as again:
        state = again.get(f"/tutor/sessions/{session['id']}").json()
        assert state["messages"] == session["messages"]
        assert _send(again, session["id"], "variance")["phase"] in {"mastery", "answer"}


def test_unknown_session_and_question(client: TestClient) -> None:
    assert client.get("/tutor/sessions/nope").status_code == 404
    assert client.post("/tutor/sessions", json={"question_id": "nope"}).status_code == 404


def test_leak_detector() -> None:
    assert leaks_answer(f"Well, {REFERENCE[:80]} indeed", REFERENCE)
    assert not leaks_answer("What happens to the variance as d_k grows?", REFERENCE)
