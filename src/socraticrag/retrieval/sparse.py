"""BM25 sparse vectors for Qdrant keyword search.

Documents get BM25 term-frequency weights computed here; Qdrant applies IDF
server-side (`Modifier.IDF`), so the index stays correct as papers are added
or deleted without recomputing corpus statistics. Queries are binary term
vectors. Tokens are hashed to 31-bit ids, which is language-agnostic and works
for Devanagari as well as Latin script.
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

from qdrant_client import models

# `\w` misses combining marks (Devanagari matras/virama), which would split words.
_TOKEN = re.compile(r"[\w\u0300-\u036f\u0900-\u097f]+", re.UNICODE)
K1 = 1.2
B = 0.75
AVG_DOC_LEN = 180.0  # tokens; fixed prior so weights need no global pass

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was "
    "were which with we our can each into than then there these they their so such not".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with English stopwords removed and light stemming.

    Args:
        text: Any text.

    Returns:
        Tokens in order.
    """
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def _stem(token: str) -> str:
    """Strip common English plural/verb suffixes (cheap, deterministic)."""
    if len(token) <= 4 or not token.isascii():
        return token
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + ("y" if suffix == "ies" else "")
    return token


def _token_id(token: str) -> int:
    return zlib.crc32(token.encode()) & 0x7FFFFFFF


def document_vector(text: str) -> models.SparseVector:
    """BM25 TF-saturated weights for a passage.

    Args:
        text: Passage text.

    Returns:
        Sparse vector keyed by hashed token id.
    """
    tokens = tokenize(text)
    norm = K1 * (1 - B + B * len(tokens) / AVG_DOC_LEN)
    weights: dict[int, float] = {}
    for token, tf in Counter(tokens).items():
        idx = _token_id(token)
        weights[idx] = weights.get(idx, 0.0) + tf * (K1 + 1) / (tf + norm)
    return models.SparseVector(indices=list(weights), values=list(weights.values()))


def query_vector(text: str) -> models.SparseVector:
    """Binary term vector for a query (IDF is applied by Qdrant).

    Args:
        text: Query text.

    Returns:
        Sparse vector keyed by hashed token id.
    """
    ids = sorted({_token_id(t) for t in tokenize(text)})
    return models.SparseVector(indices=ids, values=[1.0] * len(ids))


if __name__ == "__main__":
    print(tokenize("Why are the scores divided by the square root of d_k?"))
    print(document_vector("attention attention heads"))
