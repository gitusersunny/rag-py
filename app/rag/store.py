"""app/rag/store.py — In-memory document + chunk store with a vector index.

A real system would use pgvector / Qdrant / Pinecone. Here we keep it simple so
the whole pipeline lives in one process and is easy to inspect.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from threading import Lock
from typing import Dict, List, Optional

import numpy as np

from .chunking import Chunk, DEFAULT_CHUNKING, chunk_document
from .embeddings import EmbeddingModel, cosine, vector_brief


@dataclass
class Document:
    id: str
    name: str
    content: str
    created_at: float
    chunks: List[Chunk]
    total_tokens: int


@dataclass
class IndexedChunk:
    chunk: Chunk
    vector: np.ndarray


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    doc_name: str


class RAGStore:
    """Thread-safe in-memory store."""

    def __init__(self) -> None:
        self._docs: Dict[str, Document] = {}
        self._index: List[IndexedChunk] = []
        self._model = EmbeddingModel()
        self._query_cache: Dict[str, np.ndarray] = {}
        self._lock = Lock()

    # ---- internal ----
    def _rebuild_index(self) -> None:
        """Two passes: observe all chunks (for IDF), then embed each one."""
        self._model = EmbeddingModel()
        self._index = []
        all_chunks: List[Chunk] = []
        for doc in self._docs.values():
            all_chunks.extend(doc.chunks)
        for ch in all_chunks:
            self._model.observe(ch.text)
        for ch in all_chunks:
            self._index.append(IndexedChunk(chunk=ch, vector=self._model.embed(ch.text)))
        self._query_cache.clear()

    # ---- mutations ----
    def add_document(self, name: str, content: str) -> Document:
        with self._lock:
            doc_id = f"doc_{uuid.uuid4().hex[:12]}"
            chunks = chunk_document(doc_id, content, DEFAULT_CHUNKING)
            total_tokens = sum(c.token_count for c in chunks)
            doc = Document(
                id=doc_id,
                name=name,
                content=content,
                created_at=time.time(),
                chunks=chunks,
                total_tokens=total_tokens,
            )
            self._docs[doc_id] = doc
            self._rebuild_index()
            return doc

    def remove_document(self, doc_id: str) -> bool:
        with self._lock:
            existed = self._docs.pop(doc_id, None) is not None
            if existed:
                self._rebuild_index()
            return existed

    def clear(self) -> None:
        with self._lock:
            self._docs.clear()
            self._index = []
            self._model = EmbeddingModel()
            self._query_cache.clear()

    # ---- queries ----
    def list_documents(self) -> List[Document]:
        return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)

    def get_document(self, doc_id: str) -> Optional[Document]:
        return self._docs.get(doc_id)

    def embed_query(self, text: str) -> np.ndarray:
        cached = self._query_cache.get(text)
        if cached is not None:
            return cached
        v = self._model.embed(text)
        self._query_cache[text] = v
        return v

    def retrieve(self, query: str, k: int = 5) -> List[RetrievedChunk]:
        if not self._index:
            return []
        qv = self.embed_query(query)
        scored: List[RetrievedChunk] = []
        for ic in self._index:
            doc = self._docs.get(ic.chunk.doc_id)
            scored.append(RetrievedChunk(
                chunk=ic.chunk,
                score=cosine(qv, ic.vector),
                doc_name=doc.name if doc else "unknown",
            ))
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def stats(self) -> dict:
        docs = self.list_documents()
        total_chunks = sum(len(d.chunks) for d in docs)
        total_tokens = sum(d.total_tokens for d in docs)
        avg_chunk_tokens = round(total_tokens / total_chunks) if total_chunks else 0
        m = self._model.stats()
        return {
            "docCount": len(docs),
            "totalChunks": total_chunks,
            "totalTokens": total_tokens,
            "avgChunkTokens": avg_chunk_tokens,
            "embeddingDim": m.dim,
            "vocabSize": m.vocab_size,
            "indexSize": len(self._index),
        }

    def preview_vector(self, chunk_id: str) -> Optional[str]:
        for ic in self._index:
            if ic.chunk.id == chunk_id:
                return vector_brief(ic.vector)
        return None


# Singleton.
_store = RAGStore()


def get_store() -> RAGStore:
    return _store
