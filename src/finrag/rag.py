from __future__ import annotations

import re

from finrag.chunking import TextChunker
from finrag.entities import FinancialEntityExtractor
from finrag.models import Answer, Document
from finrag.retrieval import EntityAwareReranker, TfidfSemanticIndex


class FinancialRAG:
    """Retrieval augmented financial QA with extracted entities and citations."""

    def __init__(
        self,
        chunker: TextChunker | None = None,
        index: TfidfSemanticIndex | None = None,
        extractor: FinancialEntityExtractor | None = None,
        reranker: EntityAwareReranker | None = None,
    ) -> None:
        self.chunker = chunker or TextChunker()
        self.index = index or TfidfSemanticIndex()
        self.extractor = extractor or FinancialEntityExtractor()
        self.reranker = reranker or EntityAwareReranker()

    def ingest(self, documents: list[Document]) -> None:
        chunks = self.chunker.split(documents)
        self.index.build(chunks)

    def ask(self, query: str, top_k: int = 4) -> Answer:
        initial_results = self.index.search(query, top_k=max(top_k * 3, top_k))
        results = self.reranker.rerank(query, initial_results)[:top_k]
        context = "\n".join(result.chunk.text for result in results)
        entities = self.extractor.extract(context)
        answer = self._synthesize_answer(query, results, entities)
        return Answer(query=query, answer=answer, citations=results, entities=entities)

    def _synthesize_answer(self, query: str, results, entities) -> str:
        if not results:
            return "No relevant financial context was found for the query."

        query_terms = {term for term in query.lower().split() if len(term) > 3}
        chosen_sentences: list[str] = []
        for result in results:
            for sentence in self._sentences(result.chunk.text):
                sentence_terms = set(sentence.lower().split())
                if query_terms & sentence_terms:
                    chosen_sentences.append(sentence)
                if len(chosen_sentences) >= 3:
                    break
            if len(chosen_sentences) >= 3:
                break

        if not chosen_sentences:
            chosen_sentences = [self._sentences(results[0].chunk.text)[0]]

        metric_entities = [
            entity.text for entity in entities
            if entity.label in {"REVENUE", "EBITDA", "NET_INCOME", "OPERATING_CASH_FLOW", "GROSS_MARGIN", "EPS"}
        ][:5]
        metric_summary = f" Key extracted financial signals: {', '.join(metric_entities)}." if metric_entities else ""
        return " ".join(chosen_sentences) + metric_summary

    def _sentences(self, text: str) -> list[str]:
        normalized = text.replace("\n", " ")
        sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", normalized) if sentence.strip()]
        return sentences or [normalized]
