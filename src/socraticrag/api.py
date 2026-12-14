"""FastAPI app factory and HTTP routes.

Run: `uv run uvicorn socraticrag.api:app --reload`
"""

from __future__ import annotations

import hashlib
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, File, Query, Request, UploadFile, status
from fastapi import Path as Path_
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from socraticrag.container import Container
from socraticrag.db import Chunk, Concept, Paper, PaperStatus, Question, QuestionLevel
from socraticrag.deps import (
    AppError,
    ConflictError,
    NotFoundError,
    RetrievalError,
    Settings,
    UploadError,
    get_settings,
    register_error_handlers,
)
from socraticrag.ingest.pages import render_page
from socraticrag.ingest.pipeline import ingest_paper, recover_interrupted
from socraticrag.ingest.sources import fetch_paper
from socraticrag.observability import (
    INGEST_LATENCY,
    INGESTIONS,
    ReadinessOut,
    add_request_context,
    configure_logging,
    setup_tracing,
)
from socraticrag.retrieval.answer import answer_question
from socraticrag.retrieval.retriever import Retriever
from socraticrag.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    ConceptOutAPI,
    HealthResponse,
    ImportRequest,
    ModelUsageOut,
    PaperOut,
    QuestionOutAPI,
    SearchHitOut,
    SessionOut,
    StartSessionRequest,
    StudentMessage,
    UsageOut,
)
from socraticrag.security import Guard
from socraticrag.tutor.questions import generate_study_material
from socraticrag.tutor.service import SessionView, TutorService

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


def get_container(request: Request) -> Container:
    """FastAPI dependency: the app's service container."""
    container: Container = request.app.state.container
    return container


ContainerDep = Annotated[Container, Depends(get_container)]


def _image_url(paper_id: str, chunk_id: str) -> str:
    return f"/papers/{paper_id}/chunks/{chunk_id}/image"


def get_tutor(request: Request) -> TutorService:
    """FastAPI dependency: the tutor session service."""
    tutor: TutorService = request.app.state.tutor
    return tutor


TutorDep = Annotated[TutorService, Depends(get_tutor)]


def _session_out(view: SessionView) -> SessionOut:
    return SessionOut.model_validate(vars(view))


def retriever_for(c: Container) -> Retriever:
    """Build a retriever from the container's services and settings."""
    return Retriever(c.db, c.store, c.embedder, c.settings.retrieval_mode)


def _ready_paper(c: Container, paper_id: str) -> Paper:
    with c.db.session() as session:
        paper = session.get(Paper, paper_id)
    if paper is None:
        raise NotFoundError(f"Paper {paper_id} not found")
    if paper.status != PaperStatus.READY:
        raise ConflictError(f"Paper is {paper.status}, not ready")
    return paper


def _store_pdf(
    c: Container,
    data: bytes,
    filename: str,
    *,
    title: str | None = None,
    source_url: str | None = None,
    authors: list[str] | None = None,
    abstract: str | None = None,
) -> tuple[Paper, bool]:
    """Validate and save a PDF, deduplicating by content hash.

    Returns:
        The paper and whether it was newly created (ingestion must be started).

    Raises:
        UploadError: Not a PDF.
    """
    if not data.startswith(PDF_MAGIC):
        raise UploadError("Only PDF files are accepted", status_code=415)
    digest = hashlib.sha256(data).hexdigest()
    with c.db.session() as session:
        existing = session.scalars(
            select(Paper).where(Paper.sha256 == digest, Paper.status != PaperStatus.FAILED)
        ).first()
        if existing is not None:
            return existing, False
        paper = Paper(
            filename=filename[:255],
            file_path="",
            sha256=digest,
            title=title,
            source_url=source_url,
            authors=authors or [],
            abstract=abstract,
        )
        session.add(paper)
        session.flush()
        path = c.settings.uploads_dir / f"{paper.id}.pdf"
        path.write_bytes(data)
        paper.file_path = str(path)
    return paper, True


def _run_ingestion(c: Container, paper_id: str) -> None:
    """Background task: ingest, then generate questions.

    Errors are already recorded on the paper row, so they are logged, not raised.
    """
    start = time.perf_counter()
    try:
        ingest_paper(c, paper_id)
    except AppError:
        INGESTIONS.labels("failed").inc()
        logger.info("paper %s marked failed", paper_id)
        return
    INGESTIONS.labels("ready").inc()
    INGEST_LATENCY.observe(time.perf_counter() - start)
    _run_question_generation(c, paper_id)


def _run_question_generation(c: Container, paper_id: str) -> None:
    """Background task: errors are recorded in `questions_status`."""
    try:
        generate_study_material(c, paper_id)
    except AppError:
        logger.info("question generation failed for %s", paper_id)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI app with error handlers and routes.

    Args:
        settings: Overrides the environment settings (used by tests).

    Returns:
        A configured FastAPI app.
    """
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.container = Container.build(cfg)
        if recovered := recover_interrupted(app.state.container):
            logger.warning("marked %d interrupted ingestions as failed", recovered)
        app.state.tutor = TutorService(app.state.container)
        try:
            yield
        finally:
            app.state.tutor.close()
            app.state.container.close()

    configure_logging(cfg.log_level, cfg.log_json)
    app = FastAPI(
        title="SocraticRAG",
        version="0.1.0",
        description="Multilingual, multimodal Socratic tutor over research papers.",
        lifespan=lifespan,
        dependencies=[Depends(Guard(cfg))],
    )
    register_error_handlers(app)
    add_request_context(app)
    setup_tracing(app, cfg)
    if cfg.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cfg.cors_origins,
            allow_methods=["GET", "POST", "DELETE"],
            allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
        )

    @app.get("/ready", response_model=ReadinessOut, tags=["ops"])
    def ready(c: ContainerDep) -> JSONResponse:
        """Readiness probe: SQLite and Qdrant answer.

        Returns:
            200 with per-dependency status, or 503 if any check fails.
        """
        checks: dict[str, str] = {}
        try:
            with c.db.session() as session:
                session.execute(text("SELECT 1"))
            checks["database"] = "ok"
        except SQLAlchemyError as exc:
            checks["database"] = f"error: {type(exc).__name__}"
        try:
            c.store.ping()
            checks["vector_store"] = "ok"
        except RetrievalError as exc:
            checks["vector_store"] = f"error: {exc.message}"
        ok = all(v == "ok" for v in checks.values())
        body = ReadinessOut(status="ok" if ok else "unavailable", checks=checks)
        return JSONResponse(body.model_dump(), status_code=200 if ok else 503)

    @app.get("/usage", response_model=UsageOut, tags=["ops"])
    def usage(c: ContainerDep) -> UsageOut:
        """Model calls used today per model, budget left, pauses and cache stats.

        Returns:
            Usage summary.
        """
        cfg_ = c.settings
        guards = c.guards
        used = guards.ledger.today()
        models = set(used)
        if cfg_.llm_provider != "fake":
            models |= {cfg_.gemini_model, cfg_.gemini_fast_model}
        limit = guards.ledger.limit or None
        return UsageOut(
            day=guards.ledger.day(),
            resets_in_seconds=int(guards.ledger.seconds_until_reset()),
            models={
                m: ModelUsageOut(
                    used=used.get(m, 0),
                    limit=limit,
                    remaining=max(limit - used.get(m, 0), 0) if limit else None,
                    paused_for_seconds=int(guards.breaker.remaining(m)),
                )
                for m in sorted(models)
            },
            cache_entries=guards.cache.size() if guards.cache else None,
            cache_hits=guards.cache.hits if guards.cache else 0,
            cache_misses=guards.cache.misses if guards.cache else 0,
        )

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def metrics() -> Response:
        """Prometheus metrics.

        Returns:
            Text exposition format.
        """
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        """Send browsers to the interactive API docs."""
        return RedirectResponse("/docs")

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    async def health() -> HealthResponse:
        """Liveness probe.

        Returns:
            `{"status": "ok"}` while the process is serving requests.
        """
        return HealthResponse(status="ok")

    @app.post(
        "/papers",
        response_model=PaperOut,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["papers"],
    )
    def upload_paper(
        c: ContainerDep,
        background: BackgroundTasks,
        file: Annotated[UploadFile, File(description="Research paper PDF")],
    ) -> Paper:
        """Store a PDF and start ingestion in the background.

        Uploading the same bytes again returns the existing paper.

        Returns:
            The paper row (status `pending` until ingestion finishes).
        """
        limit = c.settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise UploadError(f"File exceeds {c.settings.max_upload_mb} MB", status_code=413)
        paper, created = _store_pdf(c, data, file.filename or "upload.pdf")
        if created:
            background.add_task(_run_ingestion, c, paper.id)
        return paper

    @app.post(
        "/papers/import",
        response_model=PaperOut,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["papers"],
    )
    def import_paper(c: ContainerDep, background: BackgroundTasks, body: ImportRequest) -> Paper:
        """Import from an arXiv id/URL or a direct https PDF link, then ingest.

        Returns:
            The paper row (status `pending` until ingestion finishes).
        """
        fetched = fetch_paper(body.reference, c.settings.max_upload_mb * 1024 * 1024)
        paper, created = _store_pdf(
            c,
            fetched.data,
            fetched.filename,
            title=fetched.title,
            source_url=fetched.source_url,
            authors=fetched.authors,
            abstract=fetched.abstract,
        )
        if created:
            background.add_task(_run_ingestion, c, paper.id)
        return paper

    @app.get("/papers/{paper_id}/pages/{page}/image", tags=["papers"])
    def page_image(
        c: ContainerDep,
        paper_id: str,
        page: Annotated[int, Path_(ge=1)],
        highlight: Annotated[str | None, Query(description="Chunk id to highlight")] = None,
    ) -> Response:
        """The original page as PNG, optionally with a cited chunk highlighted.

        Returns:
            PNG image.
        """
        with c.db.session() as session:
            paper = session.get(Paper, paper_id)
            chunk = session.get(Chunk, highlight) if highlight else None
            pdf_path = paper.file_path if paper else ""
            text = chunk.text if chunk is not None and chunk.paper_id == paper_id else None
        if paper is None:
            raise NotFoundError(f"Paper {paper_id} not found")
        png = render_page(Path(pdf_path), page, highlight_text=text)
        return Response(
            png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"}
        )

    @app.get("/papers", response_model=list[PaperOut], tags=["papers"])
    def list_papers(c: ContainerDep) -> list[Paper]:
        """List papers, newest first.

        Returns:
            All papers.
        """
        with c.db.session() as session:
            return list(session.scalars(select(Paper).order_by(Paper.created_at.desc())))

    @app.get("/papers/{paper_id}", response_model=PaperOut, tags=["papers"])
    def get_paper(c: ContainerDep, paper_id: str) -> Paper:
        """Fetch one paper (poll this for ingestion status).

        Returns:
            The paper.
        """
        with c.db.session() as session:
            paper = session.get(Paper, paper_id)
        if paper is None:
            raise NotFoundError(f"Paper {paper_id} not found")
        return paper

    @app.delete("/papers/{paper_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["papers"])
    def delete_paper(c: ContainerDep, paper_id: str) -> None:
        """Delete a paper, its chunks, vectors and file."""
        with c.db.session() as session:
            paper = session.get(Paper, paper_id)
            if paper is None:
                raise NotFoundError(f"Paper {paper_id} not found")
            file_path = paper.file_path
            session.delete(paper)
        c.store.delete_paper(paper_id)
        if file_path:
            Path(file_path).unlink(missing_ok=True)

    @app.post("/papers/{paper_id}/ask", response_model=AskResponse, tags=["rag"])
    def ask(c: ContainerDep, paper_id: str, body: AskRequest) -> AskResponse:
        """Answer a question from the paper, citing pages.

        Returns:
            Answer, whether it was found, and citations.
        """
        _ready_paper(c, paper_id)
        result = answer_question(
            c.llm,
            retriever_for(c),
            paper_id,
            body.question,
            body.top_k or c.settings.retrieval_top_k,
        )
        return AskResponse(
            answer=result.answer,
            found=result.found,
            citations=[
                CitationOut(
                    chunk_id=cit.chunk_id,
                    kind=cit.kind,
                    page=cit.page,
                    section=cit.section,
                    snippet=cit.snippet,
                    latex=cit.latex,
                    image_url=_image_url(paper_id, cit.chunk_id) if cit.has_image else None,
                )
                for cit in result.citations
            ],
        )

    @app.get("/papers/{paper_id}/concepts", response_model=list[ConceptOutAPI], tags=["study"])
    def list_concepts(c: ContainerDep, paper_id: str) -> list[Concept]:
        """Concept map, prerequisites first.

        Returns:
            Concepts of the paper.
        """
        _ready_paper(c, paper_id)
        with c.db.session() as session:
            return list(
                session.scalars(
                    select(Concept).where(Concept.paper_id == paper_id).order_by(Concept.ordinal)
                )
            )

    @app.get("/papers/{paper_id}/questions", response_model=list[QuestionOutAPI], tags=["study"])
    def list_questions(
        c: ContainerDep, paper_id: str, level: QuestionLevel | None = None
    ) -> list[Question]:
        """Generated questions, easiest level first; optionally one level only.

        Returns:
            Questions of the paper.
        """
        _ready_paper(c, paper_id)
        stmt = select(Question).where(Question.paper_id == paper_id)
        if level is not None:
            stmt = stmt.where(Question.level == level)
        with c.db.session() as session:
            return list(session.scalars(stmt.order_by(Question.ordinal)))

    @app.post(
        "/papers/{paper_id}/questions:regenerate",
        response_model=PaperOut,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["study"],
    )
    def regenerate_questions(c: ContainerDep, paper_id: str, background: BackgroundTasks) -> Paper:
        """Re-run concept and question generation in the background.

        Returns:
            The paper (poll `questions_status`).
        """
        paper = _ready_paper(c, paper_id)
        if paper.questions_status == PaperStatus.PROCESSING:
            raise ConflictError("Question generation is already running")
        background.add_task(_run_question_generation, c, paper_id)
        return paper

    @app.post(
        "/tutor/sessions",
        response_model=SessionOut,
        status_code=status.HTTP_201_CREATED,
        tags=["tutor"],
    )
    def start_session(tutor: TutorDep, body: StartSessionRequest) -> SessionOut:
        """Start a Socratic session on one question.

        Returns:
            The session with the tutor's opening message.
        """
        return _session_out(tutor.start(body.question_id))

    @app.post("/tutor/sessions/{session_id}/messages", response_model=SessionOut, tags=["tutor"])
    def send_message(tutor: TutorDep, session_id: str, body: StudentMessage) -> SessionOut:
        """Send the student's reply and get the tutor's response.

        Returns:
            Updated session state and transcript.
        """
        return _session_out(tutor.send(session_id, body.content))

    @app.get("/tutor/sessions/{session_id}", response_model=SessionOut, tags=["tutor"])
    def get_session(tutor: TutorDep, session_id: str) -> SessionOut:
        """Read a session (works across server restarts).

        Returns:
            Session state and transcript.
        """
        return _session_out(tutor.get(session_id))

    @app.get("/papers/{paper_id}/chunks/{chunk_id}/image", tags=["rag"])
    def chunk_image(c: ContainerDep, paper_id: str, chunk_id: str) -> FileResponse:
        """Rendered crop of a figure, table or equation.

        Returns:
            PNG image.
        """
        with c.db.session() as session:
            chunk = session.get(Chunk, chunk_id)
        name = chunk.extra.get("image") if chunk and chunk.paper_id == paper_id else None
        if not name:
            raise NotFoundError("No image for this chunk")
        root = (c.settings.assets_dir / paper_id).resolve()
        path = (root / str(name)).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise NotFoundError("Image file missing")
        return FileResponse(path, media_type="image/png")

    @app.get("/papers/{paper_id}/search", response_model=list[SearchHitOut], tags=["rag"])
    def search(
        c: ContainerDep,
        paper_id: str,
        q: Annotated[str, Query(min_length=2, max_length=500)],
        k: Annotated[int, Query(ge=1, le=50)] = 5,
        kinds: Annotated[list[str] | None, Query(description="Filter by chunk kind")] = None,
    ) -> list[SearchHitOut]:
        """Raw retrieval results, for debugging and evals.

        Returns:
            Hits, best first.
        """
        _ready_paper(c, paper_id)
        return [
            SearchHitOut(
                chunk_id=h.id,
                kind=h.kind,
                section=h.section,
                page=h.page_start,
                score=h.score,
                text=h.text,
                image_url=_image_url(paper_id, h.id) if h.extra.get("image") else None,
            )
            for h in retriever_for(c).retrieve(paper_id, q, k, kinds)
        ]

    return app


app = create_app()
