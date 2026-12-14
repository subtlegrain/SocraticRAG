"""Provider-neutral interfaces for chat models and embedders.

Everything above this layer depends only on these protocols, so Gemini, Groq,
local models and deterministic fakes are interchangeable via settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ImagePart:
    """Raw image bytes passed to a multimodal model.

    Attributes:
        data: Encoded image bytes.
        mime_type: e.g. `image/png`.
    """

    data: bytes
    mime_type: str = "image/png"


@runtime_checkable
class LLMClient(Protocol):
    """A chat model that returns text or schema-validated objects."""

    name: str

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Return free-form text for a prompt."""
        ...

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Return an instance of `schema` produced by the model (JSON mode)."""
        ...


@runtime_checkable
class Embedder(Protocol):
    """Turns text into dense vectors for semantic search."""

    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (may use a different task type than documents)."""
        ...
