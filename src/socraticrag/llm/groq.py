"""Groq fallback client and a primary/secondary failover wrapper.

Groq exposes an OpenAI-compatible REST API, so a thin `httpx` client is enough
and avoids another SDK. `FallbackLLM` tries the primary model and switches to
the fallback only on `LLMError` (rate limit exhausted, outage, bad output).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
from pydantic import SecretStr, ValidationError

from socraticrag.deps import LLMError
from socraticrag.llm.base import ImagePart, LLMClient, T

logger = logging.getLogger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient:
    """Text-only `LLMClient` for Groq-hosted open models."""

    def __init__(self, api_key: SecretStr, model: str, timeout: float = 60.0) -> None:
        """Configure the client.

        Args:
            api_key: Groq API key.
            model: Groq model id.
            timeout: Request timeout in seconds.
        """
        self._api_key = api_key
        self.model = model
        self.timeout = timeout
        self.name = f"groq:{model}"

    def _chat(self, messages: list[dict[str, str]], json_mode: bool) -> str:
        key = self._api_key.get_secret_value()
        if not key:
            raise LLMError("GROQ_API_KEY not set")
        body: dict[str, Any] = {"model": self.model, "messages": messages, "temperature": 0.3}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        try:
            response = httpx.post(
                GROQ_URL,
                json=body,
                headers={"Authorization": f"Bearer {key}"},
                timeout=self.timeout,
            )
            response.raise_for_status()
            return str(response.json()["choices"][0]["message"]["content"])
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            raise LLMError("Groq request failed") from exc

    @staticmethod
    def _messages(prompt: str, system: str | None) -> list[dict[str, str]]:
        head = [{"role": "system", "content": system}] if system else []
        return [*head, {"role": "user", "content": prompt}]

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Return free-form text (images are not supported and raise)."""
        if images:
            raise LLMError("Groq fallback does not accept images")
        return self._chat(self._messages(prompt, system), json_mode=False)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Return a validated `schema` instance using JSON mode plus the schema in the prompt."""
        if images:
            raise LLMError("Groq fallback does not accept images")
        spec = json.dumps(schema.model_json_schema())
        full = f"{prompt}\n\nReply with one JSON object matching this JSON Schema:\n{spec}"
        raw = self._chat(self._messages(full, system), json_mode=True)
        try:
            return schema.model_validate_json(raw)
        except ValidationError as exc:
            raise LLMError(f"Groq reply did not match {schema.__name__}") from exc


class FallbackLLM:
    """Try `primary`; on `LLMError` retry the same request on `fallback`."""

    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        """Wrap two clients.

        Args:
            primary: Preferred model.
            fallback: Used when the primary fails.
        """
        self.primary = primary
        self.fallback = fallback
        self.name = f"{primary.name}|{fallback.name}"

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Generate text with failover."""
        try:
            return self.primary.generate(prompt, system=system, images=images)
        except LLMError as exc:
            if images:
                raise
            logger.warning("primary LLM failed (%s); using %s", exc.message, self.fallback.name)
            return self.fallback.generate(prompt, system=system)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Generate a structured object with failover."""
        try:
            return self.primary.generate_structured(prompt, schema, system=system, images=images)
        except LLMError as exc:
            if images:
                raise
            logger.warning("primary LLM failed (%s); using %s", exc.message, self.fallback.name)
            return self.fallback.generate_structured(prompt, schema, system=system)


if __name__ == "__main__":
    from socraticrag.deps import get_settings

    s = get_settings()
    try:
        print(GroqClient(s.groq_api_key, s.groq_model).generate("Say ok."))
    except LLMError as err:
        print("skipped:", err.message)
