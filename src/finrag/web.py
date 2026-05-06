from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from finrag.ingestion import DocumentLoader
from finrag.models import Answer, Document
from finrag.rag import FinancialRAG


DEFAULT_DOCS = Path("examples/docs")


class RAGApp:
    def __init__(self, docs_path: str | Path = DEFAULT_DOCS) -> None:
        self.docs_path = Path(docs_path)
        self.loader = DocumentLoader()
        self.rag = FinancialRAG()
        self.documents: list[Document] = []
        self.reload()

    def reload(self) -> dict[str, object]:
        self.documents = self.loader.load_path(self.docs_path)
        self.rag.ingest(self.documents)
        return {
            "document_count": len(self.documents),
            "docs_path": str(self.docs_path),
            "sources": [document.metadata.get("source", document.id) for document in self.documents],
        }

    def ask(self, query: str, top_k: int = 4) -> Answer:
        return self.rag.ask(query, top_k=top_k)


def create_handler(app: RAGApp):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self._send_html(INDEX_HTML)
            elif parsed.path == "/api/status":
                self._send_json(app.reload())
            else:
                self.send_error(404, "Not found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != "/api/ask":
                self.send_error(404, "Not found")
                return

            length = int(self.headers.get("Content-Length", "0"))
            try:
                payload = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send_json({"error": "Request body must be valid JSON"}, status=400)
                return
            query = str(payload.get("query", "")).strip()
            top_k = int(payload.get("top_k", 4))
            if not query:
                self._send_json({"error": "Query is required"}, status=400)
                return

            answer = app.ask(query, top_k=top_k)
            self._send_json(serialize_answer(answer))

        def log_message(self, format: str, *args: object) -> None:
            return

        def _send_html(self, html: str, status: int = 200) -> None:
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: dict[str, object], status: int = 200) -> None:
            body = json.dumps(data, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def serialize_answer(answer: Answer) -> dict[str, object]:
    return {
        "query": answer.query,
        "answer": answer.answer,
        "citations": [
            {
                "source": result.chunk.metadata.get("source", result.chunk.document_id),
                "chunk_id": result.chunk.id,
                "score": round(result.score, 4),
                "text": result.chunk.text,
            }
            for result in answer.citations
        ],
        "entities": [
            {
                "label": entity.label,
                "text": entity.text,
                "normalized": entity.normalized,
            }
            for entity in answer.entities
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Financial RAG web UI")
    parser.add_argument("--docs", default=str(DEFAULT_DOCS), help="File or directory to index")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=8765, help="Port to bind")
    parser.add_argument("--open", action="store_true", help="Open the UI in the default browser")
    args = parser.parse_args()

    app = RAGApp(args.docs)
    server = ThreadingHTTPServer((args.host, args.port), create_handler(app))
    url = f"http://{args.host}:{args.port}"
    print(f"Financial RAG UI running at {url}")
    print(f"Indexing documents from {app.docs_path}")
    if args.open:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    server.serve_forever()


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Financial RAG Intelligence</title>
  <style>
    :root {
      color-scheme: light;
      --ink: #19212a;
      --muted: #637083;
      --line: #d7dde5;
      --panel: #ffffff;
      --wash: #f3f6f8;
      --accent: #167c80;
      --accent-dark: #0f5f63;
      --warn: #a35c00;
      --good: #23764c;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--wash);
      color: var(--ink);
    }
    header {
      min-height: 112px;
      padding: 28px 32px 22px;
      background: #fdfefe;
      border-bottom: 1px solid var(--line);
      display: flex;
      align-items: flex-end;
      justify-content: space-between;
      gap: 24px;
    }
    h1 {
      margin: 0;
      font-size: 28px;
      line-height: 1.15;
      font-weight: 760;
      letter-spacing: 0;
    }
    .status {
      color: var(--muted);
      font-size: 14px;
      text-align: right;
      max-width: 460px;
    }
    main {
      width: min(1240px, calc(100vw - 32px));
      margin: 24px auto;
      display: grid;
      grid-template-columns: minmax(0, 1.2fr) minmax(320px, 0.8fr);
      gap: 20px;
      align-items: start;
    }
    section {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      min-width: 0;
    }
    .ask {
      padding: 18px;
    }
    label {
      display: block;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 8px;
      font-weight: 650;
    }
    textarea {
      width: 100%;
      min-height: 118px;
      resize: vertical;
      border: 1px solid var(--line);
      border-radius: 6px;
      padding: 14px;
      font: inherit;
      color: var(--ink);
      background: #fbfcfd;
    }
    textarea:focus {
      outline: 2px solid rgba(22, 124, 128, 0.2);
      border-color: var(--accent);
    }
    .toolbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      margin-top: 14px;
    }
    .control {
      display: flex;
      align-items: center;
      gap: 10px;
      color: var(--muted);
      font-size: 14px;
    }
    input[type="range"] {
      accent-color: var(--accent);
    }
    button {
      border: 0;
      border-radius: 6px;
      padding: 10px 14px;
      font: inherit;
      font-weight: 720;
      background: var(--accent);
      color: #ffffff;
      cursor: pointer;
    }
    button:hover { background: var(--accent-dark); }
    button:disabled {
      cursor: wait;
      background: #8ba8aa;
    }
    .answer {
      margin-top: 18px;
      padding: 16px;
      border: 1px solid var(--line);
      border-radius: 8px;
      background: #fbfcfd;
      line-height: 1.55;
      min-height: 120px;
    }
    .placeholder {
      color: var(--muted);
    }
    .side {
      display: grid;
      gap: 20px;
    }
    .panel-header {
      padding: 14px 16px;
      border-bottom: 1px solid var(--line);
      font-weight: 760;
    }
    .list {
      padding: 12px;
      display: grid;
      gap: 10px;
      max-height: 430px;
      overflow: auto;
    }
    .item {
      border: 1px solid var(--line);
      border-radius: 8px;
      padding: 12px;
      background: #ffffff;
    }
    .meta {
      display: flex;
      gap: 10px;
      flex-wrap: wrap;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 6px;
    }
    .score {
      color: var(--good);
      font-weight: 760;
    }
    .entity-grid {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      padding: 12px;
      min-height: 64px;
    }
    .entity {
      border: 1px solid #c8e0e1;
      background: #eef8f8;
      color: #164f52;
      border-radius: 999px;
      padding: 6px 9px;
      font-size: 12px;
      max-width: 100%;
      overflow-wrap: anywhere;
    }
    .entity strong {
      margin-right: 4px;
    }
    .error {
      color: #8a1f11;
      background: #fff2ef;
      border-color: #f0b8ad;
    }
    @media (max-width: 860px) {
      header {
        align-items: flex-start;
        flex-direction: column;
      }
      .status {
        text-align: left;
      }
      main {
        grid-template-columns: 1fr;
      }
      .toolbar {
        align-items: stretch;
        flex-direction: column;
      }
      button {
        width: 100%;
      }
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Financial RAG Intelligence</h1>
    </div>
    <div class="status" id="status">Loading index status...</div>
  </header>
  <main>
    <section class="ask">
      <label for="query">Ask a financial document question</label>
      <textarea id="query">What revenue and profitability did Acme report in FY2025?</textarea>
      <div class="toolbar">
        <div class="control">
          <span>Top K</span>
          <input id="topK" type="range" min="1" max="8" value="4">
          <strong id="topKValue">4</strong>
        </div>
        <button id="askButton">Ask</button>
      </div>
      <div class="answer placeholder" id="answer">Run a query to see an answer with citations and extracted financial entities.</div>
    </section>
    <div class="side">
      <section>
        <div class="panel-header">Citations</div>
        <div class="list" id="citations"></div>
      </section>
      <section>
        <div class="panel-header">Extracted Entities</div>
        <div class="entity-grid" id="entities"></div>
      </section>
    </div>
  </main>
  <script>
    const statusEl = document.querySelector("#status");
    const queryEl = document.querySelector("#query");
    const topKEl = document.querySelector("#topK");
    const topKValueEl = document.querySelector("#topKValue");
    const askButton = document.querySelector("#askButton");
    const answerEl = document.querySelector("#answer");
    const citationsEl = document.querySelector("#citations");
    const entitiesEl = document.querySelector("#entities");

    topKEl.addEventListener("input", () => {
      topKValueEl.textContent = topKEl.value;
    });

    askButton.addEventListener("click", ask);
    queryEl.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key === "Enter") ask();
    });

    async function loadStatus() {
      const response = await fetch("/api/status");
      const status = await response.json();
      statusEl.textContent = `${status.document_count} document(s) indexed from ${status.docs_path}`;
    }

    async function ask() {
      askButton.disabled = true;
      answerEl.className = "answer placeholder";
      answerEl.textContent = "Searching indexed documents...";
      citationsEl.innerHTML = "";
      entitiesEl.innerHTML = "";
      try {
        const response = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ query: queryEl.value, top_k: Number(topKEl.value) })
        });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Request failed");
        renderAnswer(data);
      } catch (error) {
        answerEl.className = "answer error";
        answerEl.textContent = error.message;
      } finally {
        askButton.disabled = false;
      }
    }

    function renderAnswer(data) {
      answerEl.className = "answer";
      answerEl.textContent = data.answer;
      citationsEl.innerHTML = data.citations.map(citation => `
        <article class="item">
          <div class="meta">
            <span>${escapeHtml(citation.source)}</span>
            <span class="score">${citation.score}</span>
          </div>
          <div>${escapeHtml(citation.text)}</div>
        </article>
      `).join("") || `<div class="item placeholder">No citations returned.</div>`;
      entitiesEl.innerHTML = data.entities.map(entity => `
        <span class="entity"><strong>${escapeHtml(entity.label)}</strong>${escapeHtml(entity.text)}</span>
      `).join("") || `<span class="placeholder">No entities extracted.</span>`;
    }

    function escapeHtml(value) {
      return String(value)
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");
    }

    loadStatus();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
