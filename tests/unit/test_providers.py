"""Gemini and Groq clients against stubbed transports (no network)."""

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel, SecretStr

from socraticrag.deps import LLMError
from socraticrag.llm import gemini as gemini_mod
from socraticrag.llm.fake import FakeLLM
from socraticrag.llm.gemini import GeminiClient, GeminiEmbedder
from socraticrag.llm.groq import FallbackLLM, GroqClient


class Out(BaseModel):
    answer: str


class _Models:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls: list[dict[str, Any]] = []

    def _next(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    generate_content = _next
    embed_content = _next


def _gemini(responses: list[Any]) -> tuple[GeminiClient, _Models]:
    client = GeminiClient(SecretStr("k"), "m")
    models = _Models(responses)
    client._client = SimpleNamespace(models=models)  # type: ignore[assignment]
    return client, models


def _api_error(code: int) -> genai_errors.APIError:
    return genai_errors.APIError(code, {"error": {"message": "x", "status": "X"}})


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gemini_mod.GeminiClient._call.retry, "sleep", lambda _s: None)  # type: ignore[attr-defined]
    monkeypatch.setattr(gemini_mod.GeminiEmbedder._embed.retry, "sleep", lambda _s: None)  # type: ignore[attr-defined]


def test_missing_key_raises_at_call_time() -> None:
    with pytest.raises(LLMError, match="GEMINI_API_KEY not set"):
        GeminiClient(SecretStr(""), "m").generate("hi")


def test_structured_uses_parsed_or_validates_text() -> None:
    client, models = _gemini(
        [
            SimpleNamespace(parsed=Out(answer="a"), text=""),
            SimpleNamespace(parsed=None, text='{"answer": "b"}'),
        ]
    )
    assert client.generate_structured("q", Out).answer == "a"
    assert client.generate_structured("q", Out).answer == "b"
    assert models.calls[0]["config"].response_mime_type == "application/json"


def test_invalid_json_becomes_llm_error() -> None:
    client, _ = _gemini([SimpleNamespace(parsed=None, text="not json")])
    with pytest.raises(LLMError, match="did not match Out"):
        client.generate_structured("q", Out)


def test_rate_limit_is_retried_then_succeeds() -> None:
    client, models = _gemini([_api_error(429), _api_error(503), SimpleNamespace(text="ok")])
    assert client.generate("q") == "ok"
    assert len(models.calls) == 3


def test_client_error_is_not_retried() -> None:
    client, models = _gemini([_api_error(400)])
    with pytest.raises(LLMError, match="400"):
        client.generate("q")
    assert len(models.calls) == 1


def test_embedder_batches_and_normalises() -> None:
    emb = GeminiEmbedder(SecretStr("k"), "e", dim=2)
    batch = lambda n: SimpleNamespace(embeddings=[SimpleNamespace(values=[3.0, 4.0])] * n)  # noqa: E731
    models = _Models([batch(100), batch(50)])
    emb._client = SimpleNamespace(models=models)  # type: ignore[assignment]
    vectors = emb.embed_documents(["t"] * 150)
    assert len(vectors) == 150 and vectors[0] == pytest.approx([0.6, 0.8])
    assert models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"


def _groq_response(content: str, status: int = 200) -> httpx.Response:
    return httpx.Response(
        status,
        json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request("POST", "https://api.groq.com"),
    )


def test_groq_structured_sends_schema_and_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: dict[str, Any] = {}

    def post(url: str, **kwargs: Any) -> httpx.Response:
        sent.update(kwargs)
        return _groq_response('{"answer": "g"}')

    monkeypatch.setattr(httpx, "post", post)
    out = GroqClient(SecretStr("k"), "llama").generate_structured("q", Out, system="s")
    assert out.answer == "g"
    assert sent["json"]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in sent["json"]["messages"][-1]["content"]
    assert sent["headers"]["Authorization"] == "Bearer k"


def test_groq_http_error_becomes_llm_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(httpx, "post", lambda url, **kw: _groq_response("", 500))
    with pytest.raises(LLMError, match="Groq request failed"):
        GroqClient(SecretStr("k"), "llama").generate("q")


class _Failing(FakeLLM):
    name = "failing"

    def generate(self, *a: Any, **k: Any) -> str:
        raise LLMError("down")

    def generate_structured(self, *a: Any, **k: Any) -> Any:
        raise LLMError("down")


def test_fallback_switches_on_llm_error_but_not_for_images() -> None:
    from socraticrag.llm.base import ImagePart

    llm = FallbackLLM(_Failing(), FakeLLM(["backup"]))
    assert llm.generate("q") == "backup"
    assert llm.generate_structured("q", Out).answer
    with pytest.raises(LLMError):
        llm.generate("q", images=[ImagePart(b"x")])


def _quota_error(delay: str, quota_id: str) -> genai_errors.APIError:
    return genai_errors.APIError(
        429,
        {
            "error": {
                "message": "quota",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {"violations": [{"quotaId": quota_id}]},
                    {"retryDelay": delay},
                ],
            }
        },
    )


def test_daily_quota_is_not_retried_and_says_so() -> None:
    client, models = _gemini(
        [_quota_error("1484s", "GenerateRequestsPerDayPerProjectPerModel-FreeTier")]
    )
    with pytest.raises(LLMError, match="quota exhausted.*about 25 minutes") as info:
        client.generate("q")
    assert info.value.status_code == 429
    assert len(models.calls) == 1


def test_short_rate_limit_is_still_retried() -> None:
    client, models = _gemini(
        [
            _quota_error("2s", "GenerateRequestsPerMinutePerProjectPerModel"),
            SimpleNamespace(text="ok"),
        ]
    )
    assert client.generate("q") == "ok"
    assert len(models.calls) == 2
