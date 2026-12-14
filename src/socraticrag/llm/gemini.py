"""Gemini chat and embedding clients (google-genai SDK).

The API key is checked on first use, not at import, so the app and the test
suite start without one. Transient failures (429, 5xx) are retried with
exponential backoff; everything else surfaces as `LLMError`.
"""

from __future__ import annotations

import logging
import math
from typing import Any, cast

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import SecretStr, ValidationError
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from socraticrag.deps import LLMError, QuotaExceededError
from socraticrag.llm.base import ImagePart, T
from socraticrag.observability import LLM_TOKENS

logger = logging.getLogger(__name__)

EMBED_BATCH = 100  # Gemini batch limit per embed_content request.


MAX_RETRY_DELAY_S = 60.0


def _retry_delay(exc: genai_errors.APIError) -> float | None:
    """Server-suggested wait from a 429's `RetryInfo`, in seconds, if present."""
    details = exc.details if isinstance(exc.details, dict) else {}
    for item in details.get("error", {}).get("details", []):
        delay = str(item.get("retryDelay", ""))
        if delay.endswith("s"):
            try:
                return float(delay[:-1])
            except ValueError:
                return None
    return None


def _quota_exhausted(exc: BaseException) -> bool:
    """A 429 that waiting a few seconds cannot fix (daily quota, long retry delay)."""
    if not isinstance(exc, genai_errors.APIError) or exc.code != 429:
        return False
    delay = _retry_delay(exc)
    return "PerDay" in str(exc.details) or (delay is not None and delay > MAX_RETRY_DELAY_S)


def _is_transient(exc: BaseException) -> bool:
    """True for rate limits and server errors worth retrying."""
    if not isinstance(exc, genai_errors.APIError) or _quota_exhausted(exc):
        return False
    return exc.code == 429 or exc.code >= 500


def _humanise(seconds: float) -> str:
    """Readable wait: 'about 25 minutes', 'about 23 hours'."""
    minutes = round(seconds / 60)
    if minutes < 90:
        return f"about {max(minutes, 1)} minute{'s' if minutes != 1 else ''}"
    return f"about {round(minutes / 60)} hours"


def _api_error(exc: genai_errors.APIError, what: str, model: str) -> LLMError:
    """Map an SDK error to `LLMError` with an actionable message."""
    if _quota_exhausted(exc):
        delay = _retry_delay(exc)
        when = f"; try again in {_humanise(delay)}" if delay else ""
        return QuotaExceededError(
            f"Gemini quota exhausted for {model} (plan limit reached{when})", model, delay
        )
    return LLMError(f"Gemini {what} failed ({exc.code})")


def _record_tokens(model: str, response: Any) -> None:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return
    for kind, value in (
        ("input", usage.prompt_token_count),
        ("output", usage.candidates_token_count),
        ("thinking", usage.thoughts_token_count),
    ):
        if value:
            LLM_TOKENS.labels(model, kind).inc(value)


_retry = retry(
    retry=retry_if_exception(_is_transient),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1, max=20),
    reraise=True,
)


class _GeminiBase:
    """Lazily builds one SDK client from the configured key."""

    def __init__(self, api_key: SecretStr) -> None:
        self._api_key = api_key
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            key = self._api_key.get_secret_value()
            if not key:
                raise LLMError("GEMINI_API_KEY not set")
            self._client = genai.Client(api_key=key)
        return self._client


def _contents(prompt: str, images: list[ImagePart] | None) -> list[Any]:
    parts: list[Any] = [
        types.Part.from_bytes(data=i.data, mime_type=i.mime_type) for i in images or []
    ]
    parts.append(prompt)
    return parts


class GeminiClient(_GeminiBase):
    """`LLMClient` backed by a Gemini model."""

    def __init__(
        self,
        api_key: SecretStr,
        model: str,
        temperature: float = 0.3,
        thinking_level: str | None = None,
    ) -> None:
        """Configure the client.

        Args:
            api_key: Gemini API key (may be empty until first call).
            model: Model id, e.g. `gemini-3.5-flash`.
            temperature: Sampling temperature for all calls.
            thinking_level: `minimal`, `low`, `medium` or `high`; None keeps the model default.
                Lower levels cut latency sharply for extraction-style tasks.
        """
        super().__init__(api_key)
        self.model = model
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.name = f"gemini:{model}"

    def _config(self, system: str | None, **extra: Any) -> types.GenerateContentConfig:
        thinking = (
            types.ThinkingConfig(thinking_level=types.ThinkingLevel(self.thinking_level.upper()))
            if self.thinking_level
            else None
        )
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            thinking_config=thinking,
            # The app never registers tools; skip the SDK's function-calling loop.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            **extra,
        )

    @_retry
    def _call(self, contents: list[Any], config: types.GenerateContentConfig) -> Any:
        response = self.client.models.generate_content(
            model=self.model, contents=contents, config=config
        )
        _record_tokens(self.model, response)
        return response

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Return free-form text.

        Raises:
            LLMError: Key missing, provider error, or empty reply.
        """
        config = self._config(system)
        try:
            response = self._call(_contents(prompt, images), config)
        except genai_errors.APIError as exc:
            raise _api_error(exc, "request", self.model) from exc
        if not response.text:
            raise LLMError("Gemini returned an empty response")
        return str(response.text)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Return a validated `schema` instance using Gemini JSON mode.

        Raises:
            LLMError: Key missing, provider error, or reply not matching the schema.
        """
        config = self._config(system, response_mime_type="application/json", response_schema=schema)
        try:
            response = self._call(_contents(prompt, images), config)
        except genai_errors.APIError as exc:
            raise _api_error(exc, "request", self.model) from exc
        if isinstance(response.parsed, schema):
            return response.parsed
        try:
            return schema.model_validate_json(response.text or "")
        except ValidationError as exc:
            raise LLMError(f"Gemini reply did not match {schema.__name__}") from exc


class GeminiEmbedder(_GeminiBase):
    """`Embedder` backed by Gemini embeddings with asymmetric task types."""

    def __init__(self, api_key: SecretStr, model: str, dim: int) -> None:
        """Configure the embedder.

        Args:
            api_key: Gemini API key (may be empty until first call).
            model: Embedding model id.
            dim: Output dimensionality (Matryoshka truncation).
        """
        super().__init__(api_key)
        self.model = model
        self.dim = dim
        self.name = f"gemini:{model}:{dim}"

    @_retry
    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        response = self.client.models.embed_content(
            model=self.model,
            contents=cast(Any, texts),  # SDK union type varies with optional deps
            config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim),
        )
        vectors = [list(e.values or []) for e in response.embeddings or []]
        if len(vectors) != len(texts):
            raise LLMError("Gemini returned the wrong number of embeddings")
        # Truncated Matryoshka vectors are not unit length; normalise for cosine.
        return [_normalise(v) for v in vectors]

    def _embed_all(self, texts: list[str], task_type: str) -> list[list[float]]:
        try:
            return [
                vec
                for start in range(0, len(texts), EMBED_BATCH)
                for vec in self._embed(texts[start : start + EMBED_BATCH], task_type)
            ]
        except genai_errors.APIError as exc:
            raise _api_error(exc, "embedding", self.model) from exc

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages with `RETRIEVAL_DOCUMENT`."""
        return self._embed_all(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a query with `RETRIEVAL_QUERY`."""
        return self._embed_all([text], "RETRIEVAL_QUERY")[0]


def _normalise(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


if __name__ == "__main__":
    from socraticrag.deps import get_settings

    s = get_settings()
    llm = GeminiClient(s.gemini_api_key, s.gemini_model)
    try:
        print(llm.generate("Say 'ok' and nothing else."))
    except LLMError as err:
        print("skipped:", err.message)
