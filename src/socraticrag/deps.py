"""Settings, custom exceptions and FastAPI error handlers.

All error handling for the app lives here: other modules raise the exceptions
defined below, and the handlers turn them into JSON responses.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """App settings, read from environment variables and `.env`.

    Keys default to empty so the app and tests start without them. Code that
    needs a key checks it at call time and raises `LLMError` if it is missing.

    Attributes:
        gemini_api_key: Gemini API key (embeddings, vision, answers).
        groq_api_key: Optional Groq API key (fallback, Phase 3).
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    gemini_api_key: str = ""
    groq_api_key: str = ""


settings = Settings()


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


class ParsingError(AppError):
    """The uploaded file could not be parsed."""

    status_code = 422


class RetrievalError(AppError):
    """Embedding, indexing or search failed."""

    status_code = 500


class LLMError(AppError):
    """An LLM provider call failed or is not configured."""

    status_code = 502


async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
    """Turn an `AppError` into a JSON response.

    Args:
        request: The incoming request (unused, required by FastAPI).
        exc: The raised application error.

    Returns:
        JSON `{"error": <class name>, "detail": <message>}` with the error's status code.
    """
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": type(exc).__name__,
            "detail": exc.message,
        },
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
