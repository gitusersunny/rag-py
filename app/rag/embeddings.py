"""app/rag/embeddings.py — TF-IDF embeddings via the hashing trick (numpy).

A from-scratch embedding model: TF-IDF projected onto a fixed-size vector using
feature hashing. No neural model required, which keeps the "mini" in mini-RAG
and makes every stage of the pipeline inspectable.

Why hashing? It yields a fixed-dimensional dense vector without keeping a
vocabulary table in memory. Cosine similarity over these vectors behaves like a
lightweight BM25/TF-IDF retriever — good enough to demonstrate retrieval.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

DIM = 256  # dimensionality of the embedding space

# Words (length >= 2) or individual CJK characters.
_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def _fnv1a_32(s: str) -> int:
    """Fast, deterministic 32-bit string hash (FNV-1a)."""
    h = 0x811C9DC5
    for ch in s:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def _project(token: str):
    """Map a token to (index, sign) in the hashed vector space."""
    idx = _fnv1a_32("t:" + token) % DIM
    sign = -1 if (_fnv1a_32("s:" + token) & 1) == 0 else 1
    return idx, sign


def tokenize(text: str) -> List[str]:
    matches = _TOKEN_RE.findall(text.lower())
    return [t for t in matches if len(t) >= 2 or re.match(r"[\u4e00-\u9fff]", t)]


# Small stopword list to reduce noise.
_STOP = frozenset("""
the a an and or but if then else for of to in on at by with as is are was were
be been being have has had do does did will would could should may might must can
this that these those it its they them their there here from into your you we our
i me my he she him her his hers so not no yes such than too very also any all each
""".split())


@dataclass
class CorpusStats:
    dim: int
    doc_count: int
    total_chunks: int
    vocab_size: int
    avg_chunk_tokens: int


class EmbeddingModel:
    """Maintains IDF statistics over the corpus and embeds text into vectors."""

    def __init__(self) -> None:
        self._df = np.zeros(DIM, dtype=np.float64)    # document frequency per hashed feature
        self._chunk_count = 0
        self._vocab: Set[str] = set()

    @property
    def dim(self) -> int:
        return DIM

    def observe(self, text: str) -> None:
        """Register a chunk with the corpus so IDF can be computed."""
        tokens = tokenize(text)
        seen: Set[int] = set()
        for tok in tokens:
            self._vocab.add(tok)
            if tok in _STOP:
                continue
            idx, _ = _project(tok)
            if idx not in seen:
                seen.add(idx)
                self._df[idx] += 1
        self._chunk_count += 1

    def _idf(self, idx: int) -> float:
        df = self._df[idx]
        if df <= 0 or self._chunk_count == 0:
            return 1.0
        # Smoothed IDF (BM25-style log term).
        return math.log(1 + (self._chunk_count - df + 0.5) / (df + 0.5)) + 1

    def embed(self, text: str) -> np.ndarray:
        """Compute the TF-IDF hashed vector for a piece of text (L2-normalized)."""
        v = np.zeros(DIM, dtype=np.float64)
        tokens = tokenize(text)
        if not tokens:
            return v

        tf: Dict[int, float] = {}
        for tok in tokens:
            if tok in _STOP:
                continue
            idx, sign = _project(tok)
            tf[idx] = tf.get(idx, 0.0) + sign

        for idx, weight in tf.items():
            idf = self._idf(idx)
            tf_val = 1 + math.log(abs(weight))
            v[idx] = math.copysign(tf_val, weight) * idf

        _normalize(v)
        return v

    def stats(self) -> CorpusStats:
        return CorpusStats(
            dim=DIM,
            doc_count=0,
            total_chunks=self._chunk_count,
            vocab_size=len(self._vocab),
            avg_chunk_tokens=0,
        )


def _normalize(v: np.ndarray) -> None:
    """L2-normalize a vector in place."""
    norm = float(np.sqrt(np.dot(v, v)))
    if norm == 0:
        return
    v /= norm


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity (vectors are pre-normalized, so this is a dot product)."""
    if a.shape != b.shape:
        return 0.0
    return float(np.dot(a, b))


def vector_brief(v: np.ndarray) -> str:
    """Compact UI preview of a vector."""
    parts = [f"{v[i]:.2f}" for i in range(min(8, len(v)))]
    return f"[{', '.join(parts)}, …] ({len(v)}d)"
