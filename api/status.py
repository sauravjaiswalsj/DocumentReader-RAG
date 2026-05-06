from __future__ import annotations

from http.server import BaseHTTPRequestHandler

from api._shared import get_app, send_json


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        send_json(self, get_app().reload())
