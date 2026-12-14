"""Application services wired from settings (one instance per app).

Keeping construction in one place makes the FastAPI app, the CLI evals and the
tests build exactly the same object graph, with fakes swapped in by settings.
"""

from __future__ import annotations

from dataclasses import dataclass

from socraticrag.db import Database
from socraticrag.deps import Settings
from socraticrag.llm.base import Embedder, LLMClient
from socraticrag.llm.factory import build_embedder, build_llm
from socraticrag.observability import InstrumentedEmbedder, InstrumentedLLM
from socraticrag.retrieval.store import VectorStore, collection_name


@dataclass
class Container:
    """Long-lived services shared by requests.

    Attributes:
        settings: App settings.
        db: SQLite database.
        store: Qdrant vector store.
        llm: Chat model for live tutoring and answers.
        embedder: Dense embedder.
        fast_llm: Faster, cheaper model for background work (descriptions, questions, checks).
    """

    settings: Settings
    db: Database
    store: VectorStore
    llm: LLMClient
    embedder: Embedder
    fast_llm: LLMClient

    @classmethod
    def build(cls, settings: Settings) -> Container:
        """Create data folders and all services.

        Args:
            settings: App settings.

        Returns:
            A ready container.
        """
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        embedder = InstrumentedEmbedder(build_embedder(settings))
        store = VectorStore(
            path=settings.data_dir / "qdrant",
            url=settings.qdrant_url,
            collection=collection_name(embedder.name),
            dim=embedder.dim,
        )
        llm = InstrumentedLLM(build_llm(settings))
        # With the fake provider both roles share one instance so tests script a single queue.
        fast = (
            llm
            if settings.llm_provider == "fake"
            else InstrumentedLLM(build_llm(settings, fast=True))
        )
        return cls(settings, Database(settings.database_url), store, llm, embedder, fast)

    def close(self) -> None:
        """Release file locks and connections."""
        self.store.close()
        self.db.dispose()
