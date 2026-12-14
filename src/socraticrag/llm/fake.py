"""Deterministic, offline stand-ins for the LLM and the embedder.

Used by tests, CI and keyless local demos. `FakeLLM` replays scripted replies
when given them, and otherwise builds a minimal valid object for any schema,
so new structured prompts work offline without extra wiring.
`HashEmbedder` is a hashed bag of words and character trigrams: crude but
lexical-semantic enough that retrieval tests exercise real ranking.
"""

from __future__ import annotations

import hashlib
import math
import re
import types as pytypes
from collections import deque
from enum import Enum
from typing import Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel

from socraticrag.llm.base import ImagePart, T

# `\w` misses combining marks (Devanagari matras/virama), which would split words.
_WORD = re.compile(r"[\w\u0300-\u036f\u0900-\u097f]+", re.UNICODE)


class FakeLLM:
    """`LLMClient` that never touches the network.

    Attributes:
        calls: Every (prompt, system) pair received, for assertions.
    """

    name = "fake"

    def __init__(self, script: list[str | BaseModel] | None = None) -> None:
        """Create the fake.

        Args:
            script: Replies returned in order before falling back to defaults.
        """
        self._script: deque[str | BaseModel] = deque(script or [])
        self.calls: list[tuple[str, str | None]] = []

    def push(self, *replies: str | BaseModel) -> None:
        """Queue more scripted replies."""
        self._script.extend(replies)

    def generate(
        self, prompt: str, *, system: str | None = None, images: list[ImagePart] | None = None
    ) -> str:
        """Return the next scripted string, else a fixed reply."""
        self.calls.append((prompt, system))
        if self._script and isinstance(self._script[0], str):
            return str(self._script.popleft())
        return "This is an offline answer generated without a language model."

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        *,
        system: str | None = None,
        images: list[ImagePart] | None = None,
    ) -> T:
        """Return the next scripted object of `schema`, else a synthesised one."""
        self.calls.append((prompt, system))
        if self._script and isinstance(self._script[0], schema):
            return self._script.popleft()  # type: ignore[return-value]
        return _example(schema)


def _example(schema: type[T]) -> T:
    """Build a minimal valid instance of a pydantic model."""
    values: dict[str, Any] = {}
    for name, field in schema.model_fields.items():
        if not field.is_required():
            continue
        values[name] = _example_value(field.annotation, name)
    return schema.model_validate(values)


def _example_value(annotation: Any, name: str) -> Any:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        return args[0]
    if origin in (Union, pytypes.UnionType):
        return _example_value(next(a for a in args if a is not type(None)), name)
    if origin in (list, set, tuple):
        return [_example_value(args[0], name)] if args else []
    if origin is dict:
        return {}
    if isinstance(annotation, type):
        if issubclass(annotation, BaseModel):
            return _example(annotation)
        if issubclass(annotation, Enum):
            return next(iter(annotation))
        if annotation is bool:
            return True
        if annotation is int:
            return 1
        if annotation is float:
            return 1.0
    return f"offline {name.replace('_', ' ')}"


class HashEmbedder:
    """Deterministic `Embedder` using signed feature hashing."""

    def __init__(self, dim: int = 768) -> None:
        """Create the embedder.

        Args:
            dim: Output vector size.
        """
        self.dim = dim
        self.name = f"hash:{dim}"

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = [w.lower() for w in _WORD.findall(text)]
        features = words + [w[i : i + 3] for w in words if len(w) > 3 for i in range(len(w) - 2)]
        for feat in features:
            digest = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages."""
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query."""
        return self._vector(text)


if __name__ == "__main__":

    class _Demo(BaseModel):
        answer: str
        citations: list[int]
        verdict: Literal["correct", "partial"]

    print(FakeLLM().generate_structured("q", _Demo))
    emb = HashEmbedder(16)
    a, b = emb.embed_documents(["attention heads", "attention head"])
    print("cosine:", round(sum(x * y for x, y in zip(a, b, strict=True)), 3))
