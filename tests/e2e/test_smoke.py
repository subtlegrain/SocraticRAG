"""End-to-end smoke tests: the real app through TestClient."""

import pytest
from fastapi.testclient import TestClient

from socraticrag.api import create_app


@pytest.mark.smoke
def test_health_returns_ok() -> None:
    client = TestClient(create_app())
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
