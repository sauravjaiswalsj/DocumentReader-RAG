from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Entity:
    label: str
    text: str
    start: int
    end: int
    normalized: str | None = None


@dataclass(frozen=True)
class Answer:
    query: str
    answer: str
    citations: list[SearchResult]
    entities: list[Entity]
