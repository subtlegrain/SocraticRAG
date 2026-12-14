"""Shared fixtures: isolated data dir and offline providers for every test."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from socraticrag.api import create_app
from socraticrag.deps import Settings

FIXTURES = Path(__file__).parent / "fixtures"
SAMPLE_PDF = FIXTURES / "sample.pdf"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path / "data",
        llm_provider="fake",
        embedding_provider="hash",
        embedding_dim=256,
        extract_media=False,  # ~1 s per upload; media tests opt in via `media_client`
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def media_client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings.model_copy(update={"extract_media": True}))) as c:
        yield c


def upload_sample(client: TestClient) -> str:
    """Upload the sample PDF and return its id (ingestion runs before the call returns)."""
    with SAMPLE_PDF.open("rb") as fh:
        response = client.post("/papers", files={"file": ("sample.pdf", fh, "application/pdf")})
    assert response.status_code == 202, response.text
    return str(response.json()["id"])
