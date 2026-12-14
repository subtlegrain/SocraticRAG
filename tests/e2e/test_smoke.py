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


def test_papers_survive_restart(settings: Settings) -> None:
    with TestClient(create_app(settings)) as first:
        paper_id = upload_sample(first)
    with TestClient(create_app(settings)) as second:
        listed = [p["id"] for p in second.get("/papers").json()]
        assert paper_id in listed
        hits = second.get(f"/papers/{paper_id}/search", params={"q": "masking"}).json()
        assert hits, "vectors must persist across restarts"
