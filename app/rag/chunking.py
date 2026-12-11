"""app/rag/chunking.py — Sentence-aware fixed-size chunking with overlap.

Each chunk records its character offsets in the source document so citations
can point at the exact span that was used.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    id: str          # globally unique, e.g. "<docId>#c0"
    doc_id: str
    index: int       # position within the document
    text: str
    start: int       # char offset in the original document
    end: int         # char offset (exclusive)
    token_count: int  # rough token estimate (~4 chars/token)


@dataclass
class ChunkingOptions:
    target_size: int = 600   # target chunk size in characters
    overlap: int = 120       # overlap between consecutive chunks
    min_size: int = 80       # don't emit chunks smaller than this (last excepted)


DEFAULT_CHUNKING = ChunkingOptions()

# Sentence boundary: punctuation followed by whitespace. Handles CJK too.
_SENTENCE_END = re.compile(r"([.!?。！？])\s+")


def split_sentences(text: str) -> List[str]:
    """Split text into sentences, preserving the trailing punctuation."""
    # Use chr(0) as the split marker; a function replacer avoids the
    # regex template parser choking on \x00 escape sequences.
    sep = chr(0)
    marked = _SENTENCE_END.sub(lambda m: m.group(1) + sep, text)
    return [s.strip() for s in marked.split(sep) if s.strip()]


def rough_token_count(text: str) -> int:
    return max(1, len(text) // 4)


def chunk_document(doc_id: str, raw_text: str, options: ChunkingOptions = DEFAULT_CHUNKING) -> List[Chunk]:
    """Chunk a document into overlapping, sentence-aligned passages."""
    text = raw_text.replace("\r\n", "\n").strip()
    if not text:
        return []

    sentences = split_sentences(text)
    if not sentences:
        return []

    chunks: List[Chunk] = []
    cursor = 0          # char cursor in original text
    sent_idx = 0
    chunk_index = 0

    while sent_idx < len(sentences):
        acc = ""
        acc_start = cursor
        consumed = 0

        # Greedily pack sentences until we hit target_size.
        while sent_idx < len(sentences):
            sent = sentences[sent_idx]
            if acc and len(acc) + len(sent) > options.target_size:
                break
            acc = f"{acc} {sent}" if acc else sent
            consumed += 1
            sent_idx += 1
            pos = text.find(sent, cursor)
            if pos != -1:
                cursor = pos + len(sent)
            if len(acc) >= options.target_size:
                break

        if not acc:
            break

        # Locate the real char range in the source.
        probe = acc[: min(40, len(acc))]
        start = text.find(probe, acc_start)
        real_start = start if start != -1 else acc_start
        real_end = min(real_start + len(acc), len(text))

        chunks.append(Chunk(
            id=f"{doc_id}#c{chunk_index}",
            doc_id=doc_id,
            index=chunk_index,
            text=acc,
            start=real_start,
            end=real_end,
            token_count=rough_token_count(acc),
        ))
        chunk_index += 1

        # Apply overlap by rewinding some sentences.
        if options.overlap > 0 and sent_idx < len(sentences):
            rewind = 0
            back_chars = 0
            while rewind < consumed - 1 and back_chars < options.overlap:
                back_chars += len(sentences[sent_idx - 1 - rewind]) + 1
                rewind += 1
            if rewind > 0:
                sent_idx -= rewind
                first_kept = sentences[sent_idx]
                pos = text.find(first_kept, max(0, real_start - options.overlap - 50))
                if pos != -1:
                    cursor = pos

    # Merge a tiny trailing chunk into the previous one.
    if len(chunks) >= 2 and len(chunks[-1].text) < options.min_size:
        last = chunks.pop()
        prev = chunks[-1]
        prev.text = f"{prev.text} {last.text}"
        prev.end = last.end
        prev.token_count = rough_token_count(prev.text)

    return chunks
