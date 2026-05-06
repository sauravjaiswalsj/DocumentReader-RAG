from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from finrag.models import Entity


@dataclass(frozen=True)
class EvaluationResult:
    true_positive: int
    false_positive: int
    false_negative: int

    @property
    def precision(self) -> float:
        denominator = self.true_positive + self.false_positive
        return self.true_positive / denominator if denominator else 0.0

    @property
    def recall(self) -> float:
        denominator = self.true_positive + self.false_negative
        return self.true_positive / denominator if denominator else 0.0

    @property
    def f1(self) -> float:
        denominator = self.precision + self.recall
        return 2 * self.precision * self.recall / denominator if denominator else 0.0


class FinancialEntityExtractor:
    """Regex and context-based extraction for common financial document entities."""

    PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        ("CURRENCY_AMOUNT", re.compile(r"(?<!\w)(?:(?:USD|EUR|GBP|\$)\s?\d+(?:,\d{3})*(?:\.\d+)?|\d+(?:,\d{3})*(?:\.\d+)?\s?(?:million|billion|m|bn|b))\s?(?:million|billion|m|bn|b)?", re.I)),
        ("PERCENTAGE", re.compile(r"(?<!\w)-?\d+(?:\.\d+)?\s?%")),
        ("DATE", re.compile(r"\b(?:Q[1-4]\s?)?(?:FY)?20\d{2}\b|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+20\d{2}\b", re.I)),
        ("TICKER", re.compile(r"\b[A-Z]{1,5}:[A-Z]{1,5}\b|\([A-Z]{1,5}\)")),
        ("EPS", re.compile(r"\bEPS\b\s*(?:of|was|:)?\s*\$?\s*-?\d+(?:\.\d+)?", re.I)),
    ]

    METRIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
        ("REVENUE", re.compile(r"\b(?:revenue|sales)\b.{0,60}?(?:USD|EUR|GBP)?\s?\$?\s?\d+(?:,\d{3})*(?:\.\d+)?\s?(?:million|billion|m|bn|b)?", re.I)),
        ("EBITDA", re.compile(r"\bEBITDA\b.{0,60}?(?:USD|EUR|GBP)?\s?\$?\s?\d+(?:,\d{3})*(?:\.\d+)?\s?(?:million|billion|m|bn|b)?", re.I)),
        ("NET_INCOME", re.compile(r"\bnet income\b.{0,60}?(?:USD|EUR|GBP)?\s?\$?\s?\d+(?:,\d{3})*(?:\.\d+)?\s?(?:million|billion|m|bn|b)?", re.I)),
        ("OPERATING_CASH_FLOW", re.compile(r"\b(?:operating cash flow|cash from operations)\b.{0,60}?(?:USD|EUR|GBP)?\s?\$?\s?\d+(?:,\d{3})*(?:\.\d+)?\s?(?:million|billion|m|bn|b)?", re.I)),
        ("GROSS_MARGIN", re.compile(r"\bgross margin\b.{0,40}?-?\d+(?:\.\d+)?\s?%", re.I)),
    ]

    ORG_PATTERN = re.compile(
        r"\b[A-Z][A-Za-z&.-]+(?:\s+[A-Z][A-Za-z&.-]+){0,4}\s+(?:Inc|Corp|Corporation|Ltd|Limited|PLC|LLC|Bank|Holdings)\b"
    )

    def extract(self, text: str) -> list[Entity]:
        entities: list[Entity] = []
        seen: set[tuple[str, int, int]] = set()

        for label, pattern in [*self.METRIC_PATTERNS, *self.PATTERNS, ("ORGANIZATION", self.ORG_PATTERN)]:
            for match in pattern.finditer(text):
                key = (label, match.start(), match.end())
                if key in seen:
                    continue
                seen.add(key)
                entities.append(
                    Entity(
                        label=label,
                        text=match.group().strip(),
                        start=match.start(),
                        end=match.end(),
                        normalized=self._normalize(match.group()),
                    )
                )

        entities.sort(key=lambda entity: (entity.start, entity.end, entity.label))
        return entities

    def evaluate_jsonl(self, labels_path: str | Path) -> EvaluationResult:
        true_positive = 0
        false_positive = 0
        false_negative = 0

        with Path(labels_path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                predicted = self._entity_key_set(self.extract(item["text"]))
                expected = {(entity["label"], self._normalize(entity["text"])) for entity in item["entities"]}
                true_positive += len(predicted & expected)
                false_positive += len(predicted - expected)
                false_negative += len(expected - predicted)

        return EvaluationResult(true_positive, false_positive, false_negative)

    def _entity_key_set(self, entities: list[Entity]) -> set[tuple[str, str]]:
        return {(entity.label, entity.normalized or self._normalize(entity.text)) for entity in entities}

    def _normalize(self, text: str) -> str:
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        normalized = normalized.replace(" usd ", " $")
        return normalized
