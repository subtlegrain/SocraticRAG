"""Concurrency and crash-recovery behaviour of storage."""

import threading
import uuid
from pathlib import Path

from fastapi.testclient import TestClient

from socraticrag.api import create_app
from socraticrag.container import Container
from socraticrag.db import Paper, PaperStatus
from socraticrag.deps import Settings
from socraticrag.llm.fake import HashEmbedder
from socraticrag.retrieval.store import IndexedChunk, VectorStore
from tests.conftest import SAMPLE_PDF, upload_sample


def test_embedded_store_is_safe_under_concurrent_access(tmp_path: Path) -> None:
    emb = HashEmbedder(32)
    store = VectorStore(path=tmp_path, collection="c", dim=32)
    errors: list[BaseException] = []

    def write() -> None:
        try:
            for i in range(20):
                text = f"chunk {i} about attention"
                store.upsert(
                    [IndexedChunk(str(uuid.uuid4()), "p", text, emb.embed_query(text), {})]
                )
        except BaseException as exc:  # collected for the assertion below
            errors.append(exc)

    def read() -> None:
        try:
            for _ in range(20):
                store.search(
                    paper_id="p",
                    query_text="attention",
                    query_dense=emb.embed_query("attention"),
                    limit=3,
                )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=f) for f in (write, read) * 4]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    store.close()
    assert errors == []


def test_interrupted_ingestion_is_failed_on_startup_and_reuploadable(settings: Settings) -> None:
    c = Container.build(settings)
    with c.db.session() as s:
        stuck = Paper(
            filename="sample.pdf",
            file_path=str(SAMPLE_PDF),
            sha256=__import__("hashlib").sha256(SAMPLE_PDF.read_bytes()).hexdigest(),
            status=PaperStatus.PROCESSING,
        )
        s.add(stuck)
    c.close()

    with TestClient(create_app(settings)) as client:
        assert client.get(f"/papers/{stuck.id}").json()["status"] == "failed"
        new_id = upload_sample(client)
        assert new_id != stuck.id
        assert client.get(f"/papers/{new_id}").json()["status"] == "ready"


def test_unreachable_qdrant_server_raises_retrieval_error() -> None:
    import pytest

    from socraticrag.deps import RetrievalError

    with pytest.raises(RetrievalError):
        VectorStore(url="http://127.0.0.1:1", collection="c", dim=8)
