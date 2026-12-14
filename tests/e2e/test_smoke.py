"""End-to-end smoke tests: the real app through TestClient, offline providers."""

import pytest
from fastapi.testclient import TestClient

from socraticrag.api import create_app
from socraticrag.deps import Settings
from tests.conftest import upload_sample

pytestmark = pytest.mark.smoke


def test_health_returns_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_then_ask_gives_cited_answer(client: TestClient) -> None:
    paper_id = upload_sample(client)

    paper = client.get(f"/papers/{paper_id}").json()
    assert paper["status"] == "ready", paper["error"]
    assert paper["num_pages"] == 4
    assert paper["title"].startswith("Attention Is a Soft Lookup")

    response = client.post(
        f"/papers/{paper_id}/ask", json={"question": "Why divide scores by sqrt(d_k)?"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["citations"], "answers must cite at least one source"
    assert all(1 <= c["page"] <= 4 for c in body["citations"])

    hits = client.get(f"/papers/{paper_id}/search", params={"q": "positional encoding sine"}).json()
    assert hits[0]["page"] == 3

    # Phase 2: concepts and leveled questions are generated after ingestion.
    assert client.get(f"/papers/{paper_id}").json()["questions_status"] == "ready"
    assert client.get(f"/papers/{paper_id}/concepts").json()
    questions = client.get(f"/papers/{paper_id}/questions").json()
    assert questions and {q["level"] for q in questions} <= {
        "recall",
        "understanding",
        "application",
        "critique",
    }


def test_tutor_session_reaches_mastery_check(client: TestClient) -> None:
    paper_id = upload_sample(client)
    question = client.get(f"/papers/{paper_id}/questions").json()[0]

    session = client.post("/tutor/sessions", json={"question_id": question["id"]}).json()
    assert session["phase"] == "answer"
    assert session["messages"][0]["role"] == "tutor"

    url = f"/tutor/sessions/{session['id']}/messages"
    state = client.post(url, json={"content": "Scaling keeps the softmax stable."}).json()
    assert state["phase"] == "mastery", "a correct answer leads to a transfer question"
    state = client.post(url, json={"content": "The gradients would vanish."}).json()
    assert state["phase"] == "done"
    assert [m["role"] for m in state["messages"]].count("student") == 2


def test_papers_survive_restart(settings: Settings) -> None:
    with TestClient(create_app(settings)) as first:
        paper_id = upload_sample(first)
    with TestClient(create_app(settings)) as second:
        listed = [p["id"] for p in second.get("/papers").json()]
        assert paper_id in listed
        hits = second.get(f"/papers/{paper_id}/search", params={"q": "masking"}).json()
        assert hits, "vectors must persist across restarts"


def test_figures_tables_equations_are_indexed(media_client: TestClient) -> None:
    paper_id = upload_sample(media_client)
    search = f"/papers/{paper_id}/search"

    figure = media_client.get(search, params={"q": "multi-head diagram", "kinds": "figure"}).json()
    assert figure and figure[0]["page"] == 3
    assert figure[0]["text"].startswith("Figure 1")
    image = media_client.get(figure[0]["image_url"])
    assert image.status_code == 200 and image.content.startswith(b"\x89PNG")

    table = media_client.get(search, params={"q": "cost per layer", "kinds": "table"}).json()
    assert table and "| Recurrent | O(n d^2) |" in table[0]["text"]

    equation = media_client.get(search, params={"q": "softmax", "kinds": "equation"}).json()
    assert equation and equation[0]["page"] == 2

    # Table cells and figure labels must not leak into plain text chunks.
    text_hits = media_client.get(search, params={"q": "Sequential ops Max path", "k": 20}).json()
    assert all("Sequential ops" not in h["text"] for h in text_hits if h["kind"] == "text")


def test_nepali_paper_end_to_end(client: TestClient) -> None:
    from tests.conftest import FIXTURES

    with (FIXTURES / "nepali_sample.pdf").open("rb") as fh:
        paper = client.post("/papers", files={"file": ("ne.pdf", fh, "application/pdf")}).json()
    paper = client.get(f"/papers/{paper['id']}").json()
    assert paper["status"] == "ready" and paper["language"] == "ne"

    hits = client.get(f"/papers/{paper['id']}/search", params={"q": "स्थानगत सङ्केतन"}).json()
    assert hits[0]["page"] == 3
    answer = client.post(
        f"/papers/{paper['id']}/ask", json={"question": "वर्गमूलले किन भाग गरिन्छ?"}
    ).json()
    assert answer["citations"]
    assert client.get(f"/papers/{paper['id']}/questions").json()
