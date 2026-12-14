"""Qdrant vector store: named dense + sparse vectors, hybrid search with RRF.

One collection per embedder (name derived from the embedder id), so changing
the embedding model never mixes incompatible vectors; re-ingest to switch.
Runs embedded (local folder) by default, or against a Qdrant server via URL.
"""

from __future__ import annotations

import re
import threading
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ApiException

from socraticrag.deps import RetrievalError
from socraticrag.retrieval import sparse

# Errors Qdrant raises: every client API error (HTTP status and connection
# failures in server mode), plus local-mode storage errors.
_QDRANT_ERRORS = (ApiException, ValueError, RuntimeError, OSError)

DENSE = "dense"
SPARSE = "sparse"


@dataclass(frozen=True)
class IndexedChunk:
    """What the store needs to index one chunk.

    Attributes:
        id: Chunk id (UUID string, shared with SQLite).
        paper_id: Owning paper.
        text: Text that is embedded and keyword-indexed.
        dense: Dense embedding of `text`.
        payload: Extra filterable fields (page, kind, section).
    """

    id: str
    paper_id: str
    text: str
    dense: list[float]
    payload: dict[str, Any]


@dataclass(frozen=True)
class Hit:
    """One search result.

    Attributes:
        chunk_id: Matching chunk id.
        score: Fused (RRF) or cosine score; higher is better.
    """

    chunk_id: str
    score: float


def collection_name(embedder_name: str) -> str:
    """Stable, Qdrant-safe collection name for an embedder id."""
    return "chunks_" + re.sub(r"[^a-zA-Z0-9]+", "_", embedder_name).strip("_").lower()


class VectorStore:
    """Thin, typed wrapper over `QdrantClient`."""

    def __init__(
        self, *, path: Path | None = None, url: str = "", collection: str, dim: int
    ) -> None:
        """Open Qdrant and make sure the collection exists.

        Args:
            path: Folder for embedded mode (ignored if `url` is set).
            url: Qdrant server URL.
            collection: Collection name.
            dim: Dense vector size.

        Raises:
            RetrievalError: Qdrant is unreachable or the collection has another dimension.
        """
        try:
            self.client = QdrantClient(url=url) if url else QdrantClient(path=str(path))
        except (RuntimeError, OSError) as exc:  # e.g. folder locked by another process
            raise RetrievalError(f"Cannot open Qdrant: {exc}") from exc
        self.collection = collection
        self.dim = dim
        self._remote = bool(url)
        # Embedded Qdrant is not thread-safe; FastAPI threadpool workers and
        # background ingestion share this client, so serialise local access.
        self._lock: AbstractContextManager[object] = (
            nullcontext() if self._remote else threading.Lock()
        )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        try:
            with self._lock:
                self._create_or_check()
        except _QDRANT_ERRORS as exc:
            raise RetrievalError("Qdrant collection setup failed") from exc

    def _create_or_check(self) -> None:
        if self.client.collection_exists(self.collection):
            info = self.client.get_collection(self.collection)
            vectors = info.config.params.vectors
            size = vectors[DENSE].size if isinstance(vectors, dict) else None
            if size != self.dim:
                raise RetrievalError(
                    f"Collection {self.collection} has dim {size}, expected {self.dim}"
                )
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)
            },
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        if self._remote:  # payload indexes are a no-op in embedded mode
            for field in ("paper_id", "kind"):
                self.client.create_payload_index(
                    self.collection, field, models.PayloadSchemaType.KEYWORD
                )

    def upsert(self, chunks: list[IndexedChunk]) -> None:
        """Index chunks (idempotent on chunk id).

        Raises:
            RetrievalError: Qdrant rejected the batch.
        """
        if not chunks:
            return
        points = [
            models.PointStruct(
                id=c.id,
                vector={DENSE: c.dense, SPARSE: sparse.document_vector(c.text)},
                payload={"paper_id": c.paper_id, **c.payload},
            )
            for c in chunks
        ]
        try:
            with self._lock:
                self.client.upsert(self.collection, points=points, wait=True)
        except _QDRANT_ERRORS as exc:
            raise RetrievalError("Qdrant upsert failed") from exc

    def delete_paper(self, paper_id: str) -> None:
        """Remove every point of a paper.

        Raises:
            RetrievalError: Qdrant rejected the delete.
        """
        try:
            with self._lock:
                self.client.delete(
                    self.collection,
                    points_selector=models.FilterSelector(filter=_paper_filter(paper_id)),
                    wait=True,
                )
        except _QDRANT_ERRORS as exc:
            raise RetrievalError("Qdrant delete failed") from exc

    def search(
        self,
        *,
        paper_id: str,
        query_text: str,
        query_dense: list[float],
        limit: int,
        mode: Literal["hybrid", "dense"] = "hybrid",
        kinds: list[str] | None = None,
    ) -> list[Hit]:
        """Search one paper.

        Hybrid mode runs dense and BM25 retrieval and fuses ranks with
        Reciprocal Rank Fusion, which needs no score calibration between them.

        Args:
            paper_id: Restrict results to this paper.
            query_text: Raw query (for BM25).
            query_dense: Query embedding.
            limit: Results to return.
            mode: `hybrid` or `dense`.
            kinds: Optional chunk kinds to keep (e.g. `["figure", "table"]`).

        Returns:
            Hits, best first.

        Raises:
            RetrievalError: Qdrant query failed.
        """
        flt = _paper_filter(paper_id, kinds)
        try:
            with self._lock:
                response = self._query(flt, query_text, query_dense, limit, mode)
        except _QDRANT_ERRORS as exc:
            raise RetrievalError("Qdrant search failed") from exc
        return [Hit(chunk_id=str(p.id), score=float(p.score)) for p in response.points]

    def _query(
        self,
        flt: models.Filter,
        query_text: str,
        query_dense: list[float],
        limit: int,
        mode: Literal["hybrid", "dense"],
    ) -> models.QueryResponse:
        if mode == "dense":
            return self.client.query_points(
                self.collection, query=query_dense, using=DENSE, query_filter=flt, limit=limit
            )
        depth = max(limit * 4, 20)
        return self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=query_dense, using=DENSE, filter=flt, limit=depth),
                models.Prefetch(
                    query=sparse.query_vector(query_text),
                    using=SPARSE,
                    filter=flt,
                    limit=depth,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
        )

    def ping(self) -> None:
        """Check the collection is reachable.

        Raises:
            RetrievalError: Qdrant does not answer.
        """
        try:
            with self._lock:
                self.client.collection_exists(self.collection)
        except _QDRANT_ERRORS as exc:
            raise RetrievalError("Qdrant unreachable") from exc

    def close(self) -> None:
        """Release the client (and the local folder lock)."""
        with self._lock:
            self.client.close()


def _paper_filter(paper_id: str, kinds: list[str] | None = None) -> models.Filter:
    must: list[models.Condition] = [
        models.FieldCondition(key="paper_id", match=models.MatchValue(value=paper_id))
    ]
    if kinds:
        must.append(models.FieldCondition(key="kind", match=models.MatchAny(any=kinds)))
    return models.Filter(must=must)


if __name__ == "__main__":
    import tempfile
    import uuid

    from socraticrag.llm.fake import HashEmbedder

    emb = HashEmbedder(64)
    with tempfile.TemporaryDirectory() as tmp:
        store = VectorStore(path=Path(tmp), collection=collection_name(emb.name), dim=emb.dim)
        texts = [
            "softmax attention weights",
            "positional encoding with sines",
            "recurrent networks",
        ]
        store.upsert(
            [
                IndexedChunk(str(uuid.uuid4()), "p1", t, emb.embed_query(t), {"kind": "text"})
                for t in texts
            ]
        )
        q = "sine positional encoding"
        print(store.search(paper_id="p1", query_text=q, query_dense=emb.embed_query(q), limit=2))
        store.close()
