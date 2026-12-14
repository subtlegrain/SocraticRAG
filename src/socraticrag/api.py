"""FastAPI app factory and HTTP routes."""

from fastapi import FastAPI
from pydantic import BaseModel

from socraticrag.deps import register_error_handlers


class HealthResponse(BaseModel):
    """Reply of the health check.

    Attributes:
        status: Always "ok" when the app is running.
    """

    status: str


def create_app() -> FastAPI:
    """Build the FastAPI app with error handlers and routes.

    Returns:
        A configured FastAPI app.
    """
    app = FastAPI(title="SocraticRAG")
    register_error_handlers(app)

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        """Liveness probe.

        Returns:
            `{"status": "ok"}` while the process is serving requests.
        """
        return HealthResponse(status="ok")

    return app


app = create_app()
