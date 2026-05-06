from __future__ import annotations

from http.server import BaseHTTPRequestHandler

from api._shared import ROOT, SRC, send_html

import sys

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finrag.web import INDEX_HTML


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        send_html(self, INDEX_HTML)
