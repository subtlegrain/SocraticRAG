"""Logs, metrics and traces.

- Logs: one JSON object per line (or plain text in dev) carrying the request
  id, so a single request can be followed across ingestion and LLM calls.
- Metrics: Prometheus counters/histograms for HTTP, LLM, embedding and
  ingestion, served at `/metrics`.
- Traces: OpenTelemetry spans for every request (FastAPI instrumentation)
  and every model call (`gen_ai.*` attributes), exported over OTLP when an
  endpoint is configured (Jaeger, Tempo, Langfuse, Honeycomb, ...).
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any

from fastapi import FastAPI, Request, Response
from opentelemetry import trace
from prometheus_client import Counter, Histogram
from pydantic import BaseModel

from socraticrag.deps import AppError, Settings
from socraticrag.llm.base import Embedder, ImagePart, LLMClient, T

_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"})
request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
tracer = trace.get_tracer("socraticrag")

HTTP_REQUESTS = Counter(
    "socraticrag_http_requests_total", "HTTP requests", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "socraticrag_http_request_duration_seconds", "HTTP latency", ["method", "route"]
)
LLM_REQUESTS = Counter(
    "socraticrag_llm_requests_total", "Model calls", ["provider", "operation", "outcome"]
)
LLM_LATENCY = Histogram(
    "socraticrag_llm_request_duration_seconds",
    "Model call latency",
    ["provider", "operation"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60),
)
LLM_TOKENS = Counter("socraticrag_llm_tokens_total", "Model tokens", ["model", "kind"])
LLM_CACHE = Counter("socraticrag_llm_cache_total", "Model response cache lookups", ["result"])
LLM_BLOCKED = Counter(
    "socraticrag_llm_blocked_total",
    "Calls refused before reaching the provider",
    ["model", "reason"],
)
INGESTIONS = Counter("socraticrag_ingestions_total", "Paper ingestions", ["outcome"])
INGEST_LATENCY = Histogram(
    "socraticrag_ingestion_duration_seconds",
    "Ingestion time per paper",
    buckets=(1, 2, 5, 10, 30, 60, 120, 300),
)


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON with the request id."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise one record."""
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _RequestIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        return True


def configure_logging(level: str = "INFO", as_json: bool = False) -> None:
    """Set up root logging once.

    Args:
        level: Root log level.
        as_json: JSON lines (production) instead of plain text (development).
    """
    handler = logging.StreamHandler()
    handler.addFilter(_RequestIdFilter())
    handler.setFormatter(
        JsonFormatter()
        if as_json
        else logging.Formatter("%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Our access log replaces uvicorn's; HTTP client and SDK chatter is debug-only.
    for noisy in ("uvicorn.access", "httpx", "httpx2", "httpcore", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def setup_tracing(app: FastAPI, settings: Settings) -> None:
    """Instrument FastAPI and export spans over OTLP if configured.

    Args:
        app: The app to instrument.
        settings: Reads `otel_endpoint` and `service_name`.
    """
    if settings.otel_endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider(resource=Resource.create({"service.name": settings.service_name}))
        provider.add_span_processor(
            BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{settings.otel_endpoint}/v1/traces"))
        )
        trace.set_tracer_provider(provider)
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

    FastAPIInstrumentor.instrument_app(app, excluded_urls="health,ready,metrics")


def add_request_context(app: FastAPI) -> None:
    """Middleware: request id (X-Request-ID in and out), access log, HTTP metrics.

    Args:
        app: The app to wrap.
    """
    access = logging.getLogger("socraticrag.access")

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(rid[:64])
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request_id_var.get()
            return response
        finally:
            elapsed = time.perf_counter() - start
            route = getattr(request.scope.get("route"), "path", "unmatched")
            # Client-controlled values must not become unbounded label sets.
            method = request.method if request.method in _METHODS else "OTHER"
            HTTP_REQUESTS.labels(method, route, str(status)).inc()
            HTTP_LATENCY.labels(method, route).observe(elapsed)
            # Successful reads (e.g. the UI polling ingestion status) are debug-level noise.
            log_level = logging.DEBUG if method == "GET" and status < 400 else logging.INFO
            access.log(log_level, "%s %s %d %.1fms", method, route, status, elapsed * 1000)
            request_id_var.reset(token)


class InstrumentedLLM:
    """`LLMClient` decorator adding a span, latency histogram and outcome counter."""

    def __init__(self, inner: LLMClient) -> None:
        """Wrap a client.

        Args:
            inner: The real client.
        """
        self.inner = inner
        self.name = inner.name

    def _observe(self, operation: str, prompt: str, call: Callable[[], Any]) -> Any:
        provider = self.name.split(":", 1)[0]
        with tracer.start_as_current_span(f"llm.{operation}") as span:
            span.set_attribute("gen_ai.system", provider)
            span.set_attribute("gen_ai.request.model", self.name)
            span.set_attribute("gen_ai.prompt.chars", len(prompt))
            start = time.perf_counter()
            outcome = "error"
            try:
                result = call()
                outcome = "ok"
                return result
            except AppError as exc:
                span.record_exception(exc)
                raise
            finally:
                LLM_LATENCY.labels(provider, operation).observe(time.perf_counter() - start)
                LLM_REQUESTS.labels(provider, operation, outcome).inc()
                span.set_attribute("outcome", outcome)

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Instrumented `generate`."""
        result: str = self._observe(
            "generate", prompt, lambda: self.inner.generate(prompt, system=system, images=images)
        )
        return result

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Instrumented `generate_structured`."""
        result: T = self._observe(
            f"structured.{schema.__name__}",
            prompt,
            lambda: self.inner.generate_structured(prompt, schema, system=system, images=images),
        )
        return result

    def __getattr__(self, item: str) -> Any:
        """Expose the wrapped client's extras (e.g. `FakeLLM.push` in tests)."""
        return getattr(self.inner, item)


class InstrumentedEmbedder:
    """`Embedder` decorator adding a span, latency histogram and outcome counter."""

    def __init__(self, inner: Embedder) -> None:
        """Wrap an embedder.

        Args:
            inner: The real embedder.
        """
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim

    def _observe(self, operation: str, n: int, call: Callable[[], Any]) -> Any:
        provider = self.name.split(":", 1)[0]
        with tracer.start_as_current_span(f"embed.{operation}") as span:
            span.set_attribute("gen_ai.system", provider)
            span.set_attribute("embed.batch_size", n)
            start = time.perf_counter()
            outcome = "error"
            try:
                result = call()
                outcome = "ok"
                return result
            finally:
                LLM_LATENCY.labels(provider, f"embed.{operation}").observe(
                    time.perf_counter() - start
                )
                LLM_REQUESTS.labels(provider, f"embed.{operation}", outcome).inc()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Instrumented document embedding."""
        out: list[list[float]] = self._observe(
            "documents", len(texts), lambda: self.inner.embed_documents(texts)
        )
        return out

    def embed_query(self, text: str) -> list[float]:
        """Instrumented query embedding."""
        out: list[float] = self._observe("query", 1, lambda: self.inner.embed_query(text))
        return out


class ReadinessOut(BaseModel):
    """Readiness probe result."""

    status: str
    checks: dict[str, str]
