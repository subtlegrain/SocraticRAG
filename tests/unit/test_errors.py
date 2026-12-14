"""Error handlers turn exceptions into stable JSON responses."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from socraticrag.deps import AppError, LLMError, ParsingError, register_error_handlers


def _client_raising(exc: Exception) -> TestClient:
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise exc

    return TestClient(app, raise_server_exceptions=False)


def test_app_error_uses_class_status_and_name() -> None:
    response = _client_raising(ParsingError("bad pdf")).get("/boom")
    assert response.status_code == 422
    assert response.json() == {"error": "ParsingError", "detail": "bad pdf"}


def test_status_code_override() -> None:
    response = _client_raising(AppError("gone", status_code=410)).get("/boom")
    assert response.status_code == 410


def test_llm_error_is_bad_gateway() -> None:
    assert _client_raising(LLMError("down")).get("/boom").status_code == 502


def test_unhandled_error_hides_internals() -> None:
    response = _client_raising(RuntimeError("secret stack detail")).get("/boom")
    assert response.status_code == 500
    assert "secret" not in response.text
    assert response.json()["error"] == "InternalServerError"
