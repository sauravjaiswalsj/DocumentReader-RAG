from __future__ import annotations

from http.server import BaseHTTPRequestHandler

from api._shared import get_app, read_json, send_json, serialize_answer


class handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        payload, error = read_json(self)
        if error:
            send_json(self, {"error": error}, status=400)
            return

        query = str(payload.get("query", "")).strip() if payload else ""
        top_k = int(payload.get("top_k", 4)) if payload else 4
        if not query:
            send_json(self, {"error": "Query is required"}, status=400)
            return

        send_json(self, serialize_answer(get_app().ask(query, top_k=top_k)))
