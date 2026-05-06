import tempfile
import unittest

from finrag.entities import FinancialEntityExtractor


class FinancialEntityExtractorTests(unittest.TestCase):
    def test_extracts_financial_entities(self):
        text = "Acme Financial Holdings reported FY2025 revenue of $4.8 billion, up 12%."
        entities = FinancialEntityExtractor().extract(text)
        pairs = {(entity.label, entity.text) for entity in entities}

        self.assertIn(("ORGANIZATION", "Acme Financial Holdings"), pairs)
        self.assertIn(("DATE", "FY2025"), pairs)
        self.assertIn(("REVENUE", "revenue of $4.8 billion"), pairs)
        self.assertIn(("PERCENTAGE", "12%"), pairs)

    def test_does_not_extract_percentage_numbers_as_currency(self):
        text = "Gross margin expanded to 43.5%."
        entities = FinancialEntityExtractor().extract(text)
        pairs = {(entity.label, entity.text) for entity in entities}

        self.assertIn(("PERCENTAGE", "43.5%"), pairs)
        self.assertNotIn(("CURRENCY_AMOUNT", "43.5"), pairs)

    def test_evaluates_accuracy(self):
        with tempfile.TemporaryDirectory() as directory:
            labels = f"{directory}/labels.jsonl"
            with open(labels, "w", encoding="utf-8") as handle:
                handle.write(
                    '{"text":"EBITDA was $1.1 billion.","entities":[{"label":"EBITDA","text":"EBITDA was $1.1 billion"}]}\n'
                )

            result = FinancialEntityExtractor().evaluate_jsonl(labels)

        self.assertEqual(result.recall, 1.0)
        self.assertGreaterEqual(result.true_positive, 1)


if __name__ == "__main__":
    unittest.main()
