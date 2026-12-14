"""Local ONNX embeddings via FastEmbed (optional `local` extra).

Gives real semantic retrieval without an API key, which makes the retrieval
eval meaningful offline and lets a multilingual model be compared with Gemini.
"""

from __future__ import annotations

from typing import Any

from socraticrag.deps import RetrievalError


class FastEmbedEmbedder:
    """`Embedder` backed by a FastEmbed ONNX model."""

    def __init__(self, model: str) -> None:
        """Load the model (downloaded and cached on first use).

        Args:
            model: FastEmbed model id, e.g. `BAAI/bge-small-en-v1.5`.

        Raises:
            RetrievalError: The `local` extra is not installed.
        """
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RetrievalError("Install the local extra: uv sync --extra local") from exc
        self._model: Any = TextEmbedding(model_name=model)
        self.dim = int(self._model.embedding_size)
        self.name = f"fastembed:{model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages."""
        return [v.tolist() for v in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Embed a query."""
        return next(iter(self._model.query_embed(text))).tolist()  # type: ignore[no-any-return]


if __name__ == "__main__":
    emb = FastEmbedEmbedder("BAAI/bge-small-en-v1.5")
    print(emb.name, emb.dim, len(emb.embed_query("hello")))
