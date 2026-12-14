"""Auth, rate limiting, request ids, metrics and readiness."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from socraticrag.api import create_app
from socraticrag.deps import Settings
from tests.conftest import upload_sample


@pytest.fixture
def secured(settings: Settings) -> Iterator[TestClient]:
    cfg = settings.model_copy(update={"api_keys": SecretStr("k1,k2"), "rate_limit_per_minute": 3})
    with TestClient(create_app(cfg)) as c:
        yield c


def test_api_key_required_except_ops(secured: TestClient) -> None:
    assert secured.get("/papers").status_code == 401
    assert secured.get("/papers", headers={"X-API-Key": "wrong"}).status_code == 401
    assert secured.get("/papers", headers={"X-API-Key": "k2"}).status_code == 200
    assert secured.get("/health").status_code == 200
    assert secured.get("/ready").status_code == 200


def test_rate_limit_returns_429_with_retry_after(secured: TestClient) -> None:
    headers = {"X-API-Key": "k1"}
    codes = [secured.get("/papers", headers=headers).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    limited = secured.get("/papers", headers=headers)
    assert int(limited.headers["Retry-After"]) >= 1
    # Another key has its own bucket.
    assert secured.get("/papers", headers={"X-API-Key": "k2"}).status_code == 200


def test_request_id_is_echoed_or_generated(client: TestClient) -> None:
    assert client.get("/health", headers={"X-Request-ID": "abc"}).headers["X-Request-ID"] == "abc"
    assert len(client.get("/health").headers["X-Request-ID"]) == 32


def test_metrics_count_requests_and_llm_calls(client: TestClient) -> None:
    paper_id = upload_sample(client)
    client.post(f"/papers/{paper_id}/ask", json={"question": "what is masking?"})
    body = client.get("/metrics").text
    assert (
        'socraticrag_http_requests_total{method="POST",route="/papers/{paper_id}/ask",status="200"}'
        in body
    )
    assert (
        'socraticrag_llm_requests_total{operation="structured._AnswerOut",outcome="ok",provider="fake"}'
        in body
    )
    assert "socraticrag_ingestions_total" in body


def test_readiness_reports_dependencies(client: TestClient) -> None:
    body = client.get("/ready").json()
    assert body == {"status": "ok", "checks": {"database": "ok", "vector_store": "ok"}}


def test_idle_buckets_are_pruned(monkeypatch: pytest.MonkeyPatch) -> None:
    from socraticrag import security

    clock = [0.0]
    monkeypatch.setattr(security.time, "monotonic", lambda: clock[0])
    bucket = security.TokenBucket(per_minute=60)
    for i in range(1000):
        bucket.take(f"ip{i}")
    assert len(bucket) == 1000
    clock[0] += 120  # every bucket has fully refilled
    bucket.take("fresh")
    assert len(bucket) == 1


def test_unknown_http_methods_share_one_label(client: TestClient) -> None:
    for verb in ("FOO1", "FOO2"):
        client.request(verb, "/health")
    body = client.get("/metrics").text
    assert 'method="OTHER"' in body
    assert "FOO1" not in body
