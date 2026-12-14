"""Usage safeguards: daily budget, circuit breaker, response cache."""

import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel, SecretStr

from socraticrag.db import Database, LlmCacheEntry, utcnow
from socraticrag.deps import LLMError, QuotaExceededError, Settings
from socraticrag.llm.factory import build_llm
from socraticrag.llm.fake import FakeLLM
from socraticrag.llm.groq import FallbackLLM
from socraticrag.llm.guard import (
    CachedLLM,
    GuardedLLM,
    ResponseCache,
    UsageGuards,
    UsageLedger,
)


class Out(BaseModel):
    answer: str


@pytest.fixture
def db(tmp_path: Path) -> Database:
    return Database(f"sqlite:///{tmp_path / 'g.db'}")


def _guards(db: Database, limit: int = 3) -> UsageGuards:
    return UsageGuards(UsageLedger(db, limit, "America/Los_Angeles"), cache=ResponseCache(db, 24))


class _Counting(FakeLLM):
    def __init__(self, fail: Exception | None = None) -> None:
        super().__init__()
        self.fail = fail
        self.n = 0

    def generate(self, prompt: str, **kw: Any) -> str:
        self.n += 1
        if self.fail:
            raise self.fail
        return f"r{self.n}"


def test_budget_stops_calls_at_the_limit(db: Database) -> None:
    inner = _Counting()
    llm = GuardedLLM(inner, "m", _guards(db, limit=2))
    assert [llm.generate("a"), llm.generate("b")] == ["r1", "r2"]
    with pytest.raises(QuotaExceededError, match="Daily budget for m is used up") as info:
        llm.generate("c")
    assert inner.n == 2 and info.value.retry_after and info.value.retry_after <= 86400


def test_budget_is_exact_under_concurrency(db: Database) -> None:
    ledger = UsageLedger(db, 5, "UTC")
    results: list[bool] = []
    threads = [
        threading.Thread(target=lambda: results.append(ledger.reserve("m"))) for _ in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 5 and ledger.today() == {"m": 5}


def test_unlimited_still_counts(db: Database) -> None:
    ledger = UsageLedger(db, 0, "UTC")
    assert all(ledger.reserve("m") for _ in range(30))
    assert ledger.today() == {"m": 30}


def test_failed_call_is_refunded(db: Database) -> None:
    guards = _guards(db)
    with pytest.raises(LLMError):
        GuardedLLM(_Counting(fail=LLMError("boom")), "m", guards).generate("a")
    assert guards.ledger.today() == {"m": 0}


def test_provider_quota_trips_breaker_without_more_calls(db: Database) -> None:
    guards = _guards(db, limit=20)
    inner = _Counting(fail=QuotaExceededError("quota", "m", retry_after=600))
    llm = GuardedLLM(inner, "m", guards)
    with pytest.raises(QuotaExceededError):
        llm.generate("a")
    with pytest.raises(QuotaExceededError, match="paused"):
        llm.generate("b")
    assert inner.n == 1  # second call never reached the provider
    assert guards.ledger.today() == {"m": 20}  # synced with the provider
    assert 590 < guards.breaker.remaining("m") <= 600


def test_cache_serves_identical_requests(db: Database) -> None:
    guards = _guards(db)
    inner = _Counting()
    llm = CachedLLM(GuardedLLM(inner, "m", guards), guards.cache)  # type: ignore[arg-type]
    assert llm.generate("same") == llm.generate("same") == "r1"
    assert llm.generate("same", system="other") == "r2"
    assert inner.n == 2 and guards.ledger.today() == {"m": 2}


def test_cache_round_trips_structured_output(db: Database) -> None:
    cache = ResponseCache(db, 24)
    fake = FakeLLM([Out(answer="x")])
    llm = CachedLLM(fake, cache)
    first = llm.generate_structured("q", Out)
    second = llm.generate_structured("q", Out)
    assert first == second == Out(answer="x") and len(fake.calls) == 1


def test_expired_cache_entries_miss_and_prune(db: Database) -> None:
    cache = ResponseCache(db, 1)
    with db.session() as s:
        s.add(
            LlmCacheEntry(
                key="k", model="m", response="old", created_at=utcnow() - timedelta(hours=2)
            )
        )
    assert cache.get("k") is None
    assert cache.prune() == 1 and cache.size() == 0


def test_budget_exhaustion_falls_back_to_second_provider(db: Database) -> None:
    guards = _guards(db, limit=1)
    primary = GuardedLLM(_Counting(), "gemini", guards)
    backup = GuardedLLM(FakeLLM(["from backup"]), "groq", guards)
    llm = FallbackLLM(primary, backup)
    assert llm.generate("a") == "r1"
    assert llm.generate("b") == "from backup"


def test_factory_wraps_real_providers(db: Database, tmp_path: Path) -> None:
    settings = Settings(_env_file=None, data_dir=tmp_path, gemini_api_key=SecretStr("k"))  # type: ignore[call-arg]
    llm = build_llm(settings, fast=True, guards=_guards(db))
    assert isinstance(llm, CachedLLM) and isinstance(llm.inner, GuardedLLM)
    assert llm.inner.model == settings.gemini_fast_model


def test_usage_endpoint(client: TestClient) -> None:
    body = client.get("/usage").json()
    assert set(body) == {
        "day",
        "resets_in_seconds",
        "models",
        "cache_entries",
        "cache_hits",
        "cache_misses",
    }
    assert 0 < body["resets_in_seconds"] <= 86400
