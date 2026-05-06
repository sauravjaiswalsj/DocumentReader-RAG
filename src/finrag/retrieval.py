from __future__ import annotations

import math
import re
from collections import Counter

from finrag.models import Chunk, SearchResult


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_&.-]*|\$?\d+(?:[.,]\d+)*(?:%|bn|m|b)?", re.IGNORECASE)


class TfidfSemanticIndex:
    """Small dependency-free semantic search index using TF-IDF cosine similarity."""

    def __init__(self) -> None:
        self.chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._vectors: list[dict[str, float]] = []
        self._norms: list[float] = []

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        tokenized = [self._tokenize(chunk.text) for chunk in chunks]
        document_frequency: Counter[str] = Counter()
        for terms in tokenized:
            document_frequency.update(set(terms))

        total = max(len(chunks), 1)
        self._idf = {
            term: math.log((1 + total) / (1 + frequency)) + 1
            for term, frequency in document_frequency.items()
        }
        self._vectors = [self._vectorize_terms(terms) for terms in tokenized]
        self._norms = [self._norm(vector) for vector in self._vectors]

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        if not self.chunks:
            return []

        query_vector = self._vectorize_terms(self._tokenize(query))
        query_norm = self._norm(query_vector)
        if query_norm == 0:
            return []

        scored: list[SearchResult] = []
        for index, vector in enumerate(self._vectors):
            denominator = query_norm * self._norms[index]
            score = self._dot(query_vector, vector) / denominator if denominator else 0.0
            if score > 0:
                scored.append(SearchResult(chunk=self.chunks[index], score=score))

        scored.sort(key=lambda result: result.score, reverse=True)
        return scored[:top_k]

    def _tokenize(self, text: str) -> list[str]:
        return [token.lower().strip(".,;:()[]{}") for token in TOKEN_RE.findall(text)]

    def _vectorize_terms(self, terms: list[str]) -> dict[str, float]:
        counts = Counter(terms)
        if not counts:
            return {}

        total = sum(counts.values())
        vector: dict[str, float] = {}
        for term, count in counts.items():
            if term in self._idf:
                vector[term] = (count / total) * self._idf[term]
        return vector

    def _dot(self, left: dict[str, float], right: dict[str, float]) -> float:
        if len(left) > len(right):
            left, right = right, left
        return sum(weight * right.get(term, 0.0) for term, weight in left.items())

    def _norm(self, vector: dict[str, float]) -> float:
        return math.sqrt(sum(weight * weight for weight in vector.values()))


class EntityAwareReranker:
    """Boosts chunks that contain query-relevant financial entity cues."""

    FINANCIAL_TERMS = {
        "revenue",
        "ebitda",
        "income",
        "cash",
        "eps",
        "margin",
        "guidance",
        "assets",
        "liabilities",
        "debt",
    }

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        query_terms = set(re.findall(r"[a-z]+", query.lower()))
        cues = query_terms & self.FINANCIAL_TERMS
        if not cues:
            return results

        reranked = []
        for result in results:
            chunk_terms = set(re.findall(r"[a-z]+", result.chunk.text.lower()))
            boost = 0.08 * len(cues & chunk_terms)
            reranked.append(SearchResult(chunk=result.chunk, score=result.score + boost))
        reranked.sort(key=lambda result: result.score, reverse=True)
        return reranked
