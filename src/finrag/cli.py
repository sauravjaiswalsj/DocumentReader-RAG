from __future__ import annotations

import argparse
import json
from pathlib import Path

from finrag.entities import FinancialEntityExtractor
from finrag.ingestion import DocumentLoader
from finrag.models import Document
from finrag.rag import FinancialRAG


DEMO_TEXT = """
Acme Financial Holdings reported FY2025 revenue of $4.8 billion, up 12% year over year.
EBITDA was $1.1 billion and net income reached $620 million.
Operating cash flow improved to $790 million, while gross margin expanded to 43.5%.
Management guided FY2026 revenue to a range of $5.1 billion to $5.3 billion.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Financial document intelligence RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    index_parser = subparsers.add_parser("index", help="Index documents and answer a query")
    index_parser.add_argument("path", help="File or folder containing documents")
    index_parser.add_argument("--query", required=True, help="Financial question to answer")
    index_parser.add_argument("--top-k", type=int, default=4, help="Number of retrieved chunks")

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate financial entity recognition labels")
    eval_parser.add_argument("labels", help="JSONL labels file")

    subparsers.add_parser("demo", help="Run a built-in demo")
    args = parser.parse_args()

    if args.command == "index":
        documents = DocumentLoader().load_path(args.path)
        answer = run_query(documents, args.query, args.top_k)
        print_answer(answer)
    elif args.command == "evaluate":
        result = FinancialEntityExtractor().evaluate_jsonl(args.labels)
        print(json.dumps({
            "precision": round(result.precision, 4),
            "recall": round(result.recall, 4),
            "f1": round(result.f1, 4),
            "true_positive": result.true_positive,
            "false_positive": result.false_positive,
            "false_negative": result.false_negative,
        }, indent=2))
    elif args.command == "demo":
        documents = [Document(id="demo-annual-report", text=DEMO_TEXT, metadata={"source": "demo"})]
        answer = run_query(documents, "What revenue and profitability did Acme report in FY2025?", top_k=3)
        print_answer(answer)


def run_query(documents: list[Document], query: str, top_k: int):
    rag = FinancialRAG()
    rag.ingest(documents)
    return rag.ask(query, top_k=top_k)


def print_answer(answer) -> None:
    print(f"Question: {answer.query}")
    print(f"Answer: {answer.answer}")
    print("\nCitations:")
    for result in answer.citations:
        source = result.chunk.metadata.get("source", result.chunk.document_id)
        print(f"- {source}#{result.chunk.metadata.get('chunk_index', 0)} score={result.score:.3f}")
    print("\nEntities:")
    for entity in answer.entities:
        print(f"- {entity.label}: {entity.text}")


if __name__ == "__main__":
    main()
