"""Settings, custom exceptions and FastAPI error handlers.

All error handling for the app lives here: other modules raise the exceptions
defined below, and the handlers turn them into JSON responses.
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """App settings, read from environment variables and `.env`.

    Keys default to empty so the app and tests start without them. Code that
    needs a key checks it at call time and raises `LLMError` if it is missing.
    Model ids live here, not in code, so a model retirement is a config change.

    Attributes:
        gemini_api_key: Gemini API key (embeddings, vision, answers).
        groq_api_key: Optional Groq API key (fallback LLM).
        llm_provider: Which chat model backs generation; `fake` is offline and deterministic.
        embedding_provider: Which embedder backs retrieval; `hash` is offline and deterministic.
        gemini_model: Gemini model for live tutoring and answers (quality first).
        gemini_thinking_level: Thinking level for `gemini_model` (`minimal` to `high`).
        gemini_fast_model: Gemini model for background work: figure descriptions, page
            transcription, concept maps, questions and answer-leak checks (speed first).
        gemini_embedding_model: Gemini embedding model id.
        groq_model: Groq model id used by the fallback.
        fastembed_model: Local ONNX embedding model id (`fastembed` provider).
        embedding_dim: Size of dense vectors stored in Qdrant.
        data_dir: Root folder for uploads, SQLite and the local Qdrant store.
        qdrant_url: Qdrant server URL; empty means embedded local mode under `data_dir`.
        max_upload_mb: Largest accepted PDF.
        chunk_max_chars: Target upper bound for one chunk's text.
        retrieval_top_k: Chunks returned to the answer and tutor prompts.
        retrieval_mode: `hybrid` (dense + BM25, RRF fused) or `dense` only.
        extract_media: Extract and describe figures, tables and equations.
        llm_daily_limit_per_model: Our own cap on generate calls per model per day
            (0 = unlimited). Set to the provider's free-tier limit, e.g. 20.
        llm_quota_timezone: Day boundary for the daily cap (Gemini resets at midnight Pacific).
        llm_cache_enabled: Reuse answers to identical model requests.
        llm_cache_ttl_hours: How long cached answers stay valid.
        max_equations: Equation items kept per paper (numbered first).
        max_media_descriptions: Vision calls per paper; other media keep captions.
        ocr_fallback: Re-read garbled pages (bad Devanagari encoding) from page images.
        log_level: Root log level.
        log_json: Emit JSON log lines (production).
        api_keys: Comma-separated accepted `X-API-Key` values; empty disables auth.
        rate_limit_per_minute: Requests per minute per client; 0 disables.
        cors_origins: Allowed browser origins for CORS.
        otel_endpoint: OTLP/HTTP collector base URL; empty disables trace export.
        service_name: `service.name` resource attribute for traces.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: SecretStr = SecretStr("")
    groq_api_key: SecretStr = SecretStr("")
    llm_provider: Literal["gemini", "fake"] = "gemini"
    embedding_provider: Literal["gemini", "fastembed", "hash"] = "gemini"
    gemini_model: str = "gemini-3.5-flash"
    gemini_thinking_level: str = "low"
    gemini_fast_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "gemini-embedding-001"
    groq_model: str = "llama-3.3-70b-versatile"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = Field(default=768, gt=0)
    data_dir: Path = Path("data")
    qdrant_url: str = ""
    max_upload_mb: int = Field(default=25, gt=0)
    chunk_max_chars: int = Field(default=1200, ge=200)
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    retrieval_mode: Literal["hybrid", "dense"] = "hybrid"
    extract_media: bool = True
    llm_daily_limit_per_model: int = Field(default=0, ge=0)
    llm_quota_timezone: str = "America/Los_Angeles"
    llm_cache_enabled: bool = True
    llm_cache_ttl_hours: int = Field(default=168, ge=0)
    max_equations: int = Field(default=25, ge=0)
    max_media_descriptions: int = Field(default=15, ge=0)
    ocr_fallback: bool = True
    log_level: str = "INFO"
    log_json: bool = False
    api_keys: SecretStr = SecretStr("")
    rate_limit_per_minute: int = Field(default=120, ge=0)
    cors_origins: list[str] = Field(default_factory=list)
    otel_endpoint: str = ""
    service_name: str = "socraticrag"

    @property
    def database_url(self) -> str:
        """SQLite URL inside `data_dir`."""
        return f"sqlite:///{self.data_dir / 'socraticrag.db'}"

    @property
    def api_key_set(self) -> frozenset[str]:
        """Accepted API keys (empty set means auth is off)."""
        raw = self.api_keys.get_secret_value()
        return frozenset(k.strip() for k in raw.split(",") if k.strip())

    @property
    def assets_dir(self) -> Path:
        """Folder holding rendered figure, table and equation crops."""
        return self.data_dir / "assets"

    @property
    def uploads_dir(self) -> Path:
        """Folder holding uploaded PDFs."""
        return self.data_dir / "papers"


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings, read once.

    Returns:
        The cached `Settings` instance.
    """
    return Settings()


class AppError(Exception):
    """Base class for all expected application errors.

    Attributes:
        message: Human-readable explanation, safe to show to the client.
        status_code: HTTP status code returned to the client.
    """

    status_code: int = 500

    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Create the error.

        Args:
            message: Human-readable explanation, safe to show to the client.
            status_code: Overrides the class default status code if given.
        """
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code


class NotFoundError(AppError):
    """A requested resource does not exist."""

    status_code = 404


class UploadError(AppError):
    """The upload was rejected (wrong type, empty or too large)."""

    status_code = 400


class ConflictError(AppError):
    """The resource is not in a state that allows this action (e.g. still processing)."""

    status_code = 409


class AuthError(AppError):
    """Missing or invalid API key."""

    status_code = 401


class RateLimitError(AppError):
    """Too many requests from one client.

    Attributes:
        retry_after: Seconds until a request will be accepted again.
    """

    status_code = 429

    def __init__(self, message: str, retry_after: float) -> None:
        """Create the error.

        Args:
            message: Explanation for the client.
            retry_after: Seconds to wait.
        """
        super().__init__(message)
        self.retry_after = retry_after


class ParsingError(AppError):
    """The uploaded file could not be parsed."""

    status_code = 422


class RetrievalError(AppError):
    """Embedding, indexing or search failed."""

    status_code = 500


class LLMError(AppError):
    """An LLM provider call failed or is not configured."""

    status_code = 502


class QuotaExceededError(LLMError):
    """A model's daily budget (ours or the provider's) is used up.

    Attributes:
        model: Model id the limit applies to.
        retry_after: Seconds until calls may succeed again, if known.
    """

    status_code = 429

    def __init__(self, message: str, model: str, retry_after: float | None = None) -> None:
        """Create the error.

        Args:
            message: Explanation for the client.
            model: Model id.
            retry_after: Seconds to wait, if known.
        """
        super().__init__(message)
        self.model = model
        self.retry_after = retry_after


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Turn an `AppError` into a JSON response.

    Args:
        request: The incoming request (unused, required by FastAPI).
        exc: The raised application error.

    Returns:
        JSON `{"error": <class name>, "detail": <message>}` with the error's status code.
    """
    headers = {}
    if isinstance(exc, RateLimitError | QuotaExceededError) and exc.retry_after:
        headers["Retry-After"] = str(max(1, round(exc.retry_after)))
    if isinstance(exc, AuthError):
        headers["WWW-Authenticate"] = "ApiKey"
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": type(exc).__name__,
            "detail": exc.message,
        },
        headers=headers,
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Log an unexpected error and return a generic 500.

    The traceback goes to the server log only; the client never sees internals.

    Args:
        request: The incoming request.
        exc: The unexpected exception.

    Returns:
        JSON 500 response with a generic message.
    """
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "InternalServerError", "detail": "Internal server error"},
    )


def register_error_handlers(app: FastAPI) -> None:
    """Attach the error handlers to a FastAPI app.

    Args:
        app: The app to configure.
    """
    # Starlette types handlers as taking `Exception`; a subclass handler is safe here.
    app.add_exception_handler(AppError, app_error_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, unhandled_error_handler)
