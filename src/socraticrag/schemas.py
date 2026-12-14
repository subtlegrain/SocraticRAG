"""Pydantic request and response models for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Reply of the health check.

    Attributes:
        status: Always "ok" when the app is running.
    """

    status: str


class PaperOut(BaseModel):
    """Public view of a paper."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    filename: str
    title: str | None
    language: str | None
    status: str
    error: str | None
    num_pages: int | None
    questions_status: str
    source_url: str | None = None
    authors: list[str] | None = None
    abstract: str | None = None
    created_at: datetime


class ImportRequest(BaseModel):
    """A paper to fetch: arXiv id/URL or a direct https PDF link."""

    reference: str = Field(min_length=4, max_length=2048, examples=["2106.09685"])


class AskRequest(BaseModel):
    """A question about one paper."""

    question: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    """A cited source; figures, tables and equations link to their image."""

    chunk_id: str
    kind: str = "text"
    page: int
    section: str | None
    snippet: str
    image_url: str | None = None
    latex: str | None = None


class AskResponse(BaseModel):
    """Grounded answer with citations."""

    answer: str
    found: bool
    citations: list[CitationOut]


class SearchHitOut(BaseModel):
    """One retrieval hit (debug and eval endpoint)."""

    chunk_id: str
    kind: str
    section: str | None
    page: int
    score: float
    text: str
    image_url: str | None = None


class ConceptOutAPI(BaseModel):
    """A key concept of a paper."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    summary: str
    prerequisites: list[str]
    pages: list[int]


class QuestionOutAPI(BaseModel):
    """A generated study question (reference answer withheld from students)."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    concept_id: str | None
    level: str
    text: str
    pages: list[int]


class StartSessionRequest(BaseModel):
    """Start tutoring one question."""

    question_id: str


class StudentMessage(BaseModel):
    """A student's reply."""

    content: str = Field(min_length=1, max_length=4000)


class MessageOut(BaseModel):
    """One chat turn with optional visuals.

    Attachment types: `figure` (image_url, caption, page), `chart` (Plotly spec),
    `equation` (latex, steps for KaTeX), `mermaid` (source).
    """

    role: str
    content: str
    kind: str
    attachments: list[dict[str, Any]] = Field(default_factory=list)


class SessionOut(BaseModel):
    """Tutor session state and transcript."""

    id: str
    question_id: str
    phase: str
    hint_level: int
    mastered: bool
    misconceptions: list[str]
    messages: list[MessageOut]


class ModelUsageOut(BaseModel):
    """Today's usage of one model."""

    used: int
    limit: int | None
    remaining: int | None
    paused_for_seconds: int


class UsageOut(BaseModel):
    """Model usage and cache status."""

    day: str
    resets_in_seconds: int
    models: dict[str, ModelUsageOut]
    cache_entries: int | None
    cache_hits: int
    cache_misses: int
