import unittest

from finrag.models import Document
from finrag.rag import FinancialRAG


class FinancialRAGTests(unittest.TestCase):
    def test_rag_retrieves_and_answers_with_citations(self):
        documents = [
            Document(
                id="doc-1",
                text="Contoso Bank reported FY2025 revenue of $2.4 billion. EBITDA was $510 million.",
                metadata={"source": "annual_report.txt"},
            ),
            Document(
                id="doc-2",
                text="The compensation committee reviewed board independence policies.",
                metadata={"source": "proxy.txt"},
            ),
        ]
        rag = FinancialRAG()
        rag.ingest(documents)

        answer = rag.ask("What revenue did Contoso report in FY2025?")

        self.assertIn("$2.4 billion", answer.answer)
        self.assertTrue(answer.citations)
        self.assertEqual(answer.citations[0].chunk.document_id, "doc-1")


if __name__ == "__main__":
    unittest.main()
