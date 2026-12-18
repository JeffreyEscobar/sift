"""Sentence-aware chunking with a word budget and overlap.

Splitting on sentence boundaries keeps facts intact; the overlap means a fact
that straddles a boundary still appears whole in at least one chunk.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sift_rag.types import Chunk, Document

_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for match in _SENTENCE.finditer(text):
        spans.append((start, match.start()))
        start = match.end()
    if start < len(text):
        spans.append((start, len(text)))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def chunk_document(doc: Document, max_words: int = 120, overlap_sentences: int = 1) -> list[Chunk]:
    if max_words < 10:
        raise ValueError("max_words must be at least 10")
    sentences = split_sentences(doc.text)
    chunks: list[Chunk] = []
    i = 0
    while i < len(sentences):
        words, j = 0, i
        while j < len(sentences):
            n = len(doc.text[sentences[j][0] : sentences[j][1]].split())
            if words and words + n > max_words:
                break
            words += n
            j += 1
        start, end = sentences[i][0], sentences[j - 1][1]
        chunks.append(
            Chunk(
                id=f"{doc.id}#{len(chunks)}",
                doc_id=doc.id,
                title=doc.title,
                text=doc.text[start:end].strip(),
                start=start,
                end=end,
            )
        )
        if j >= len(sentences):
            break
        i = max(j - overlap_sentences, i + 1)
    return chunks


def chunk_corpus(
    docs: Iterable[Document], max_words: int = 120, overlap_sentences: int = 1
) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, max_words, overlap_sentences))
    return out
