from fastapi.testclient import TestClient

from tests.conftest import upload_sample


def test_rejects_non_pdf(client: TestClient) -> None:
    response = client.post("/papers", files={"file": ("x.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    assert response.json()["error"] == "UploadError"


def test_rejects_oversized(client: TestClient) -> None:
    big = b"%PDF-" + b"0" * (26 * 1024 * 1024)
    assert client.post("/papers", files={"file": ("big.pdf", big)}).status_code == 413


def test_duplicate_upload_returns_same_paper(client: TestClient) -> None:
    assert upload_sample(client) == upload_sample(client)


def test_corrupt_pdf_marks_paper_failed(client: TestClient) -> None:
    response = client.post("/papers", files={"file": ("bad.pdf", b"%PDF-1.7 garbage")})
    paper = client.get(f"/papers/{response.json()['id']}").json()
    assert paper["status"] == "failed"
    assert paper["error"]


def test_ask_before_ready_or_missing(client: TestClient) -> None:
    assert client.post("/papers/nope/ask", json={"question": "why?"}).status_code == 404


def test_delete_removes_paper(client: TestClient) -> None:
    paper_id = upload_sample(client)
    assert client.delete(f"/papers/{paper_id}").status_code == 204
    assert client.get(f"/papers/{paper_id}").status_code == 404
