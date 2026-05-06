from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.web import RAGApp, serialize_answer


@lru_cache(maxsize=1)
def get_app() -> RAGApp:
    return RAGApp(ROOT / "examples" / "docs")


def read_json(handler) -> tuple[dict[str, object] | None, str | None]:
    length = int(handler.headers.get("Content-Length", "0"))
    try:
        return json.loads(handler.rfile.read(length) or b"{}"), None
    except json.JSONDecodeError:
        return None, "Request body must be valid JSON"


def send_json(handler, data: dict[str, object], status: int = 200) -> None:
    body = json.dumps(data, indent=2).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def send_html(handler, html: str, status: int = 200) -> None:
    body = html.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)
