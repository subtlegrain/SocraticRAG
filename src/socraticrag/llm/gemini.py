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

from socraticrag.deps import LLMError
from socraticrag.llm.base import ImagePart, T

logger = logging.getLogger(__name__)

EMBED_BATCH = 100  # Gemini batch limit per embed_content request.


def _is_transient(exc: BaseException) -> bool:
    """True for rate limits and server errors worth retrying."""
    return isinstance(exc, genai_errors.APIError) and (exc.code == 429 or exc.code >= 500)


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

    def __init__(self, api_key: SecretStr, model: str, temperature: float = 0.3) -> None:
        """Configure the client.

        Args:
            api_key: Gemini API key (may be empty until first call).
            model: Model id, e.g. `gemini-flash-latest`.
            temperature: Sampling temperature for all calls.
        """
        super().__init__(api_key)
        self.model = model
        self.temperature = temperature
        self.name = f"gemini:{model}"

    @_retry
    def _call(self, contents: list[Any], config: types.GenerateContentConfig) -> Any:
        return self.client.models.generate_content(
            model=self.model, contents=contents, config=config
        )

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Return free-form text.

        Raises:
            LLMError: Key missing, provider error, or empty reply.
        """
        config = types.GenerateContentConfig(
            system_instruction=system, temperature=self.temperature
        )
        try:
            response = self._call(_contents(prompt, images), config)
        except genai_errors.APIError as exc:
            raise LLMError(f"Gemini request failed ({exc.code})") from exc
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
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=self.temperature,
            response_mime_type="application/json",
            response_schema=schema,
        )
        try:
            response = self._call(_contents(prompt, images), config)
        except genai_errors.APIError as exc:
            raise LLMError(f"Gemini request failed ({exc.code})") from exc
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
            raise LLMError(f"Gemini embedding failed ({exc.code})") from exc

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
