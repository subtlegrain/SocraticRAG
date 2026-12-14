"""API-key authentication and per-client rate limiting.

Both run as one app-wide FastAPI dependency. Operational endpoints
(`/health`, `/ready`, `/metrics`) are exempt so probes and scrapers work
without credentials. Keys are compared in constant time. The limiter is a
per-client token bucket in process memory: correct for a single instance;
behind several replicas use a shared store (Redis) or the gateway's limiter.
"""

from __future__ import annotations

import hmac
import threading
import time

from fastapi import Request

from socraticrag.deps import AuthError, RateLimitError, Settings

EXEMPT_PATHS = frozenset({"/", "/health", "/ready", "/metrics"})


class TokenBucket:
    """Thread-safe token buckets keyed by client id."""

    def __init__(self, per_minute: int, burst: int | None = None) -> None:
        """Configure the limiter.

        Args:
            per_minute: Sustained rate.
            burst: Bucket size (defaults to `per_minute`).
        """
        self.rate = per_minute / 60.0
        self.capacity = float(burst or per_minute)
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()
        # A bucket idle this long has refilled completely, so dropping it is lossless.
        self._idle_after = self.capacity / self.rate if self.rate else 60.0
        self._next_prune = 0.0

    def take(self, client: str) -> float:
        """Consume one token.

        Args:
            client: Client id.

        Returns:
            0.0 if allowed, else seconds until a token is available.
        """
        now = time.monotonic()
        with self._lock:
            if now >= self._next_prune:
                self._prune(now)
            tokens, last = self._buckets.get(client, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - last) * self.rate)
            if tokens >= 1.0:
                self._buckets[client] = (tokens - 1.0, now)
                return 0.0
            self._buckets[client] = (tokens, now)
            return (1.0 - tokens) / self.rate

    def _prune(self, now: float) -> None:
        """Drop full (idle) buckets so memory stays bounded by active clients."""
        self._buckets = {k: v for k, v in self._buckets.items() if now - v[1] < self._idle_after}
        self._next_prune = now + min(self._idle_after, 60.0)

    def __len__(self) -> int:
        """Number of tracked clients."""
        return len(self._buckets)


class Guard:
    """Callable dependency enforcing auth then rate limits."""

    def __init__(self, settings: Settings) -> None:
        """Read keys and limits from settings.

        Args:
            settings: App settings.
        """
        self.keys = settings.api_key_set
        self.bucket = (
            TokenBucket(settings.rate_limit_per_minute) if settings.rate_limit_per_minute else None
        )

    def _authenticate(self, request: Request) -> str:
        if not self.keys:
            return request.client.host if request.client else "anonymous"
        supplied = request.headers.get("x-api-key", "")
        if not any(hmac.compare_digest(supplied, key) for key in self.keys):
            raise AuthError("Missing or invalid API key")
        return f"key:{supplied[:6]}"

    async def __call__(self, request: Request) -> None:
        """Reject unauthenticated or over-limit requests.

        Raises:
            AuthError: Auth is on and the key is wrong or missing.
            RateLimitError: The client exceeded its rate.
        """
        if request.url.path in EXEMPT_PATHS:
            return
        client = self._authenticate(request)
        if self.bucket is not None and (wait := self.bucket.take(client)):
            raise RateLimitError("Rate limit exceeded", retry_after=wait)


if __name__ == "__main__":
    bucket = TokenBucket(per_minute=2)
    print([bucket.take("a") for _ in range(3)])
