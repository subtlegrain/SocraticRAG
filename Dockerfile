# syntax=docker/dockerfile:1.7
# Multi-stage build: dependencies are resolved by uv from the lockfile in a
# builder stage; the runtime stage holds only the virtualenv and source and
# runs as a non-root user.

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=0
WORKDIR /app
ARG EXTRAS=""
# Layer 1: third-party dependencies only (cached until uv.lock changes).
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    uv sync --locked --no-dev --no-install-project ${EXTRAS}
# Layer 2: the project itself.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY ui ./ui
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev ${EXTRAS}

FROM python:${PYTHON_VERSION}-slim AS runtime
RUN groupadd --gid 10001 app && useradd --uid 10001 --gid app --create-home app \
    && mkdir -p /data && chown app:app /data
COPY --from=builder --chown=app:app /app /app
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/data \
    LOG_JSON=true
USER app
VOLUME ["/data"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/health').status != 200)"
CMD ["uvicorn", "socraticrag.api:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
