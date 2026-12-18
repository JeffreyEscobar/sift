from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    text: str
    title: str = ""
    start: int = 0
    end: int = 0

    @property
    def indexed_text(self) -> str:
        """Title is prepended so short chunks keep their topic signal."""
        return f"{self.title}\n{self.text}" if self.title else self.text


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    source: str = ""

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id


@dataclass(frozen=True)
class Query:
    id: str
    text: str
    relevant: frozenset[str]
