"""SQLite persistence: papers and chunk metadata.

SQLite is the source of truth for everything except vectors. Qdrant point ids
equal chunk ids, so a search hit joins back to its text, page and section here.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import JSON, DateTime, ForeignKey, Integer, String, Text, create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)


def new_id() -> str:
    """Return a new random id (UUID4 string, also valid as a Qdrant point id)."""
    return str(uuid.uuid4())


def utcnow() -> datetime:
    """Return the current time, timezone-aware UTC."""
    return datetime.now(UTC)


class PaperStatus(StrEnum):
    """Lifecycle of an uploaded paper."""

    PENDING = "pending"
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class Base(DeclarativeBase):
    """Declarative base for all tables."""


class Paper(Base):
    """An uploaded PDF and its ingestion state."""

    __tablename__ = "papers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    filename: Mapped[str] = mapped_column(String(255))
    title: Mapped[str | None] = mapped_column(String(500), default=None)
    language: Mapped[str | None] = mapped_column(String(16), default=None)
    file_path: Mapped[str] = mapped_column(String(1024))
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(16), default=PaperStatus.PENDING)
    error: Mapped[str | None] = mapped_column(Text, default=None)
    num_pages: Mapped[int | None] = mapped_column(Integer, default=None)
    questions_status: Mapped[str] = mapped_column(String(16), default=PaperStatus.PENDING)
    source_url: Mapped[str | None] = mapped_column(String(2048), default=None)
    authors: Mapped[list[str]] = mapped_column(JSON, default=list, server_default=text("'[]'"))
    abstract: Mapped[str | None] = mapped_column(Text, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    chunks: Mapped[list[Chunk]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", order_by="Chunk.ordinal"
    )
    concepts: Mapped[list[Concept]] = relationship(
        cascade="all, delete-orphan", order_by="Concept.ordinal"
    )
    questions: Mapped[list[Question]] = relationship(
        cascade="all, delete-orphan", order_by="Question.ordinal"
    )


class Chunk(Base):
    """One retrievable unit of a paper: a text passage, figure, table or equation."""

    __tablename__ = "chunks"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    kind: Mapped[str] = mapped_column(String(16), default="text")
    section: Mapped[str | None] = mapped_column(String(500), default=None)
    page_start: Mapped[int] = mapped_column(Integer)
    page_end: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    extra: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)

    paper: Mapped[Paper] = relationship(back_populates="chunks")


class QuestionLevel(StrEnum):
    """Bloom-style difficulty ladder, easiest first."""

    RECALL = "recall"
    UNDERSTANDING = "understanding"
    APPLICATION = "application"
    CRITIQUE = "critique"


class Concept(Base):
    """A key idea of a paper, with the ideas it depends on."""

    __tablename__ = "concepts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    ordinal: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(200))
    summary: Mapped[str] = mapped_column(Text)
    prerequisites: Mapped[list[str]] = mapped_column(JSON, default=list)
    pages: Mapped[list[int]] = mapped_column(JSON, default=list)


class Question(Base):
    """A generated study question with a reference answer for grading."""

    __tablename__ = "questions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    concept_id: Mapped[str | None] = mapped_column(
        ForeignKey("concepts.id", ondelete="SET NULL"), default=None
    )
    ordinal: Mapped[int] = mapped_column(Integer)
    level: Mapped[str] = mapped_column(String(16))
    text: Mapped[str] = mapped_column(Text)
    reference_answer: Mapped[str] = mapped_column(Text)
    key_points: Mapped[list[str]] = mapped_column(JSON, default=list)
    source_chunk_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    pages: Mapped[list[int]] = mapped_column(JSON, default=list)


class TutorSession(Base):
    """Index row for a tutoring session; the dialogue state lives in the checkpointer."""

    __tablename__ = "tutor_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    paper_id: Mapped[str] = mapped_column(ForeignKey("papers.id", ondelete="CASCADE"), index=True)
    question_id: Mapped[str] = mapped_column(ForeignKey("questions.id", ondelete="CASCADE"))
    phase: Mapped[str] = mapped_column(String(16), default="start")
    mastered: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )


class LlmUsage(Base):
    """Model calls made per day (the day follows the provider's quota timezone)."""

    __tablename__ = "llm_usage"

    day: Mapped[str] = mapped_column(String(10), primary_key=True)
    model: Mapped[str] = mapped_column(String(120), primary_key=True)
    requests: Mapped[int] = mapped_column(Integer, default=0)


class LlmCacheEntry(Base):
    """A cached model response keyed by a hash of the full request."""

    __tablename__ = "llm_cache"

    key: Mapped[str] = mapped_column(String(64), primary_key=True)
    model: Mapped[str] = mapped_column(String(120))
    response: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, index=True
    )


class Database:
    """Owns the engine and hands out short-lived sessions."""

    def __init__(self, url: str) -> None:
        """Create the engine and bring the schema to the latest migration.

        Args:
            url: SQLAlchemy database URL, e.g. `sqlite:///data/app.db`.
        """
        self.engine: Engine = create_engine(url, connect_args={"check_same_thread": False})
        if url.startswith("sqlite"):
            event.listen(self.engine, "connect", _sqlite_pragmas)
            event.listen(self.engine, "begin", _sqlite_begin)
        self.migrate()
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Yield a session that commits on success and rolls back on error.

        Yields:
            An open SQLAlchemy session.
        """
        with self._sessions() as session, session.begin():
            yield session

    def migrate(self) -> None:
        """Apply pending Alembic migrations (idempotent)."""
        with self.engine.begin() as conn:
            cfg = alembic_config(str(self.engine.url))
            cfg.attributes["connection"] = conn
            command.upgrade(cfg, "head")

    def dispose(self) -> None:
        """Close all pooled connections."""
        self.engine.dispose()


def alembic_config(url: str) -> Config:
    """Alembic config pointing at the packaged migrations.

    Args:
        url: Database URL.

    Returns:
        A programmatic Alembic config (no alembic.ini needed at runtime).
    """
    cfg = Config()
    cfg.set_main_option("script_location", str(Path(__file__).with_name("migrations")))
    cfg.set_main_option("sqlalchemy.url", url)
    return cfg


def _sqlite_pragmas(dbapi_conn: Any, _record: Any) -> None:
    """Take over transaction control, enable WAL and foreign keys.

    Python's sqlite3 driver commits DDL (CREATE/ALTER) immediately even inside
    a transaction, so an interrupted migration left tables behind without
    recording its version. Disabling the driver's own handling and emitting
    BEGIN ourselves (see `_sqlite_begin`) makes DDL transactional: a migration
    applies completely or not at all.
    """
    dbapi_conn.isolation_level = None
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def _sqlite_begin(conn: Any) -> None:
    """Start every SQLAlchemy transaction with an explicit BEGIN."""
    conn.exec_driver_sql("BEGIN")


if __name__ == "__main__":
    db = Database("sqlite:///:memory:")
    with db.session() as s:
        paper = Paper(filename="x.pdf", file_path="/tmp/x.pdf", sha256="0" * 64)
        paper.chunks.append(Chunk(ordinal=0, page_start=1, page_end=1, text="hello"))
        s.add(paper)
    with db.session() as s:
        loaded = s.get(Paper, paper.id)
        assert loaded is not None and loaded.chunks[0].text == "hello"
    print("db ok:", paper.id, paper.status)
