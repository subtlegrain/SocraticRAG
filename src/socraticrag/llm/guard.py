"""Usage safeguards for model calls: budget, circuit breaker and response cache.

Wrapping order (outermost first), built by the factory:

    CachedLLM -> FallbackLLM(GuardedLLM(Gemini), GuardedLLM(Groq)) -> provider

- `UsageLedger`: per-model daily call counter in SQLite. A slot is reserved
  atomically *before* the call (safe across threads and restarts) and refunded
  if the call fails for a non-quota reason. The day follows the provider's
  quota timezone (Gemini resets at midnight Pacific).
- `CircuitBreaker`: after a provider says the quota is exhausted, calls to that
  model fail instantly (no network) until the provider's retry time passes.
- `ResponseCache`: identical requests (model, system, prompt, schema, images)
  return the stored answer. Re-ingesting a paper or re-running an eval is free.

A refused call raises `QuotaExceededError` (an `LLMError`), so `FallbackLLM`
moves to the next provider when one is configured.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import delete, func, select, text

from socraticrag.db import Database, LlmCacheEntry, LlmUsage, utcnow
from socraticrag.deps import QuotaExceededError
from socraticrag.llm.base import ImagePart, LLMClient, T
from socraticrag.observability import LLM_BLOCKED, LLM_CACHE


class UsageLedger:
    """Daily call budget per model, persisted in SQLite."""

    def __init__(self, db: Database, daily_limit: int, timezone: str) -> None:
        """Configure the ledger.

        Args:
            db: Database holding the `llm_usage` table.
            daily_limit: Calls per model per day; 0 means unlimited (still counted).
            timezone: IANA zone whose midnight starts a new day.
        """
        self.db = db
        self.limit = daily_limit
        self.tz = ZoneInfo(timezone)

    def day(self) -> str:
        """Current quota day as YYYY-MM-DD."""
        return datetime.now(self.tz).date().isoformat()

    def seconds_until_reset(self) -> float:
        """Seconds until the next quota day starts."""
        now = datetime.now(self.tz)
        midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return (midnight - now).total_seconds()

    def reserve(self, model: str) -> bool:
        """Take one call from today's budget.

        Args:
            model: Model id.

        Returns:
            False if the budget is used up.
        """
        day = self.day()
        with self.db.session() as s:
            s.execute(
                text("INSERT OR IGNORE INTO llm_usage (day, model, requests) VALUES (:d, :m, 0)"),
                {"d": day, "m": model},
            )
            result = s.execute(
                text(
                    "UPDATE llm_usage SET requests = requests + 1 "
                    "WHERE day = :d AND model = :m AND (:lim = 0 OR requests < :lim)"
                ),
                {"d": day, "m": model, "lim": self.limit},
            )
            return bool(getattr(result, "rowcount", 0))

    def refund(self, model: str) -> None:
        """Give back a reserved call that never reached the provider successfully."""
        with self.db.session() as s:
            s.execute(
                text(
                    "UPDATE llm_usage SET requests = MAX(requests - 1, 0) "
                    "WHERE day = :d AND model = :m"
                ),
                {"d": self.day(), "m": model},
            )

    def exhaust(self, model: str) -> None:
        """Record that the provider refused for quota: today's budget is gone."""
        if not self.limit:
            return
        with self.db.session() as s:
            s.execute(
                text(
                    "UPDATE llm_usage SET requests = MAX(requests, :lim) "
                    "WHERE day = :d AND model = :m"
                ),
                {"d": self.day(), "m": model, "lim": self.limit},
            )

    def today(self) -> dict[str, int]:
        """Calls used today per model."""
        with self.db.session() as s:
            rows = s.scalars(select(LlmUsage).where(LlmUsage.day == self.day()))
            return {r.model: r.requests for r in rows}


class CircuitBreaker:
    """Per-model 'do not call until' times (in process memory)."""

    def __init__(self) -> None:
        """Start with every model closed (callable)."""
        self._until: dict[str, float] = {}
        self._lock = threading.Lock()

    def trip(self, model: str, seconds: float) -> None:
        """Block a model for `seconds`."""
        with self._lock:
            self._until[model] = max(self._until.get(model, 0.0), time.monotonic() + seconds)

    def remaining(self, model: str) -> float:
        """Seconds the model stays blocked (0 if callable)."""
        with self._lock:
            return max(0.0, self._until.get(model, 0.0) - time.monotonic())


class ResponseCache:
    """SQLite-backed cache of model responses."""

    def __init__(self, db: Database, ttl_hours: int) -> None:
        """Configure the cache.

        Args:
            db: Database holding the `llm_cache` table.
            ttl_hours: Entry lifetime; 0 disables expiry.
        """
        self.db = db
        self.ttl = timedelta(hours=ttl_hours) if ttl_hours else None
        self.hits = 0
        self.misses = 0

    @staticmethod
    def key(
        model: str, prompt: str, system: str | None, schema: Any, images: list[ImagePart]
    ) -> str:
        """Stable hash of everything that determines the answer."""
        payload = json.dumps(
            {
                "model": model,
                "system": system,
                "prompt": prompt,
                "schema": schema.model_json_schema() if schema else None,
                "images": [hashlib.sha256(i.data).hexdigest() for i in images],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(self, key: str) -> str | None:
        """Return a fresh cached response, if any."""
        with self.db.session() as s:
            entry = s.get(LlmCacheEntry, key)
            fresh = entry is not None and (
                self.ttl is None
                or entry.created_at.replace(tzinfo=utcnow().tzinfo) > utcnow() - self.ttl
            )
            response = entry.response if fresh and entry else None
        if response is None:
            self.misses += 1
            LLM_CACHE.labels("miss").inc()
        else:
            self.hits += 1
            LLM_CACHE.labels("hit").inc()
        return response

    def put(self, key: str, model: str, response: str) -> None:
        """Store (or refresh) a response."""
        with self.db.session() as s:
            s.merge(LlmCacheEntry(key=key, model=model, response=response, created_at=utcnow()))

    def size(self) -> int:
        """Number of stored entries."""
        with self.db.session() as s:
            return int(s.scalar(select(func.count()).select_from(LlmCacheEntry)) or 0)

    def prune(self) -> int:
        """Delete expired entries; returns how many."""
        if self.ttl is None:
            return 0
        with self.db.session() as s:
            result = s.execute(
                delete(LlmCacheEntry).where(LlmCacheEntry.created_at < utcnow() - self.ttl)
            )
            return int(getattr(result, "rowcount", 0) or 0)


@dataclass
class UsageGuards:
    """Shared safeguard state for all model clients of one app."""

    ledger: UsageLedger
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    cache: ResponseCache | None = None


class GuardedLLM:
    """Enforce the daily budget and circuit breaker around one provider model."""

    def __init__(self, inner: LLMClient, model: str, guards: UsageGuards) -> None:
        """Wrap a provider client.

        Args:
            inner: The provider client.
            model: Model id used for budget accounting.
            guards: Shared ledger and breaker.
        """
        self.inner = inner
        self.model = model
        self.guards = guards
        self.name = inner.name

    def _run(self, call: Any) -> Any:
        ledger, breaker = self.guards.ledger, self.guards.breaker
        if wait := breaker.remaining(self.model):
            LLM_BLOCKED.labels(self.model, "breaker").inc()
            raise QuotaExceededError(
                f"{self.model} is paused after hitting its quota", self.model, wait
            )
        if not ledger.reserve(self.model):
            LLM_BLOCKED.labels(self.model, "budget").inc()
            raise QuotaExceededError(
                f"Daily budget for {self.model} is used up ({ledger.limit} calls)",
                self.model,
                ledger.seconds_until_reset(),
            )
        try:
            return call()
        except QuotaExceededError as exc:
            # The provider disagrees with our count: trust it and stop calling.
            ledger.exhaust(self.model)
            breaker.trip(self.model, exc.retry_after or ledger.seconds_until_reset())
            raise
        except Exception:
            ledger.refund(self.model)
            raise

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Budgeted `generate`."""
        result: str = self._run(lambda: self.inner.generate(prompt, system=system, images=images))
        return result

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Budgeted `generate_structured`."""
        result: T = self._run(
            lambda: self.inner.generate_structured(prompt, schema, system=system, images=images)
        )
        return result


class CachedLLM:
    """Serve identical requests from the response cache."""

    def __init__(self, inner: LLMClient, cache: ResponseCache) -> None:
        """Wrap a client.

        Args:
            inner: Client (chain) to call on a miss.
            cache: Response cache.
        """
        self.inner = inner
        self.cache = cache
        self.name = inner.name

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Cached `generate`."""
        key = self.cache.key(self.name, prompt, system, None, images or [])
        if (hit := self.cache.get(key)) is not None:
            return hit
        result = self.inner.generate(prompt, system=system, images=images)
        self.cache.put(key, self.name, result)
        return result

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Cached `generate_structured`."""
        key = self.cache.key(self.name, prompt, system, schema, images or [])
        if (hit := self.cache.get(key)) is not None:
            return schema.model_validate_json(hit)
        result = self.inner.generate_structured(prompt, schema, system=system, images=images)
        self.cache.put(key, self.name, result.model_dump_json())
        return result


if __name__ == "__main__":
    import tempfile

    from socraticrag.llm.fake import FakeLLM

    with tempfile.TemporaryDirectory() as tmp:
        db = Database(f"sqlite:///{tmp}/g.db")
        guards = UsageGuards(UsageLedger(db, 2, "America/Los_Angeles"), cache=ResponseCache(db, 24))
        llm = CachedLLM(GuardedLLM(FakeLLM(), "fake", guards), guards.cache)  # type: ignore[arg-type]
        print([llm.generate(p) for p in ("a", "a", "b")], guards.ledger.today())
        try:
            llm.generate("c")
        except QuotaExceededError as err:
            print("blocked:", err.message)
