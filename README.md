# DocumentReader
## Financial Document Intelligence RAG

A lightweight Python implementation of a RAG-style document intelligence system for financial documents.

It supports:

- Ingesting folders of `.txt`, `.md`, `.csv`, and `.json` files
- Splitting documents into overlapping chunks
- Building an in-memory TF-IDF semantic search index
- Extracting financial entities such as currencies, percentages, dates, tickers, organizations, revenue, EBITDA, net income, EPS, and cash flow
- Generating cited answers from retrieved context
- Running a browser UI for question answering, citations, and extracted entities
- Evaluating financial entity recognition accuracy against labeled examples

## Architecture

Financial Docs
   |
Ingestion Layer
   |
Text Normalization
   |
Chunking
   |
Embedding / Search Index
   |
Retriever + Reranker
   |
Entity Extraction
   |
Answer Generation
   |
UI / API with Citations


## Quick Start

```bash
PYTHONPATH=src python3 -m finrag.cli demo
PYTHONPATH=src python3 -m finrag.cli index examples/docs --query "What was Acme revenue in FY2025?"
PYTHONPATH=src python3 -m finrag.cli evaluate examples/labels.jsonl
PYTHONPATH=src python3 -m unittest discover -s tests
PYTHONPATH=src python3 -m finrag.web --docs examples/docs --port 8765
```

Or install it locally and use the console script:

```bash
python3 -m pip install -e .
finrag demo
finrag-ui --docs examples/docs
```

## Project Layout

```text
src/finrag/
  chunking.py       Document chunking
  cli.py            Command-line interface
  entities.py       Financial entity extraction and evaluation
  ingestion.py      Local document loading
  rag.py            Retrieval + answer synthesis pipeline
  retrieval.py      TF-IDF semantic search index
  web.py            Dependency-free browser UI and JSON API
tests/              Unit tests
examples/           Demo documents and labels
```