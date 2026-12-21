#!/usr/bin/env python3
"""Loopback stock viewport. 127.0.0.1 only.
Protocol: goldend-osai-omega/1

Serves status JSON and the static page. Does not place orders.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from kernel.ui.stock_viewport.status import snapshot

HERE = Path(__file__).resolve().parent
HOST = "127.0.0.1"
PORT = 8765


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            page = (HERE / "index.html").read_bytes()
            self._send(200, page, "text/html; charset=utf-8")
            return
        if self.path == "/status":
            body = json.dumps(snapshot()).encode()
            self._send(200, body, "application/json")
            return
        self._send(404, b"not found", "text/plain")


def main() -> None:
    httpd = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"stock viewport http://{HOST}:{PORT}  (paper, read-only)")
    httpd.serve_forever()


if __name__ == "__main__":
    main()
