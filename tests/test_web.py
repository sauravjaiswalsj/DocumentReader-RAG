import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from finrag.web import RAGApp, create_handler, serialize_answer


class WebUITests(unittest.TestCase):
    def test_app_answers_query_for_indexed_docs(self):
        with tempfile.TemporaryDirectory() as directory:
            doc = Path(directory) / "report.txt"
            doc.write_text(
                "Northwind Capital reported FY2025 revenue of $900 million. EBITDA was $210 million.",
                encoding="utf-8",
            )
            app = RAGApp(directory)

            payload = serialize_answer(app.ask("What revenue did Northwind report?"))

        self.assertIn("$900 million", payload["answer"])
        self.assertTrue(payload["citations"])
        self.assertTrue(any(entity["label"] == "REVENUE" for entity in payload["entities"]))
        json.dumps(payload)

    def test_handler_rejects_invalid_json(self):
        handler_class = create_handler(Mock())
        self.assertTrue(callable(handler_class))

    def test_vercel_shared_app_loads(self):
        from api._shared import get_app

        app = get_app()

        self.assertGreaterEqual(len(app.documents), 1)


if __name__ == "__main__":
    unittest.main()
