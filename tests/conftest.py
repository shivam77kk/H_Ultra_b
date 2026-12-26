from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlsplit

import pytest


class EphemeralSite:
    """Real loopback HTTP server for testing fetch, redirects, auth walls, SPA, tables, charts, injections."""

    def __init__(self, handler_fn: Callable[[str, dict[str, list[str]], dict[str, str], str], tuple[int, str, str, dict[str, str]]]) -> None:
        self._handler_fn = handler_fn
        self._server = None
        self._thread = None
        self.base_url = ""

    def start(self) -> str:
        outer = self

        class _H(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                pass

            def _dispatch(self, method: str) -> None:
                parts = urlsplit(self.path)
                qs = parse_qs(parts.query)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                status, ctype, body, extra_hdrs = outer._handler_fn(parts.path, qs, hdrs, method)
                raw = body.encode("utf-8") if isinstance(body, str) else body
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw)))
                for k, v in extra_hdrs.items():
                    self.send_header(k, v)
                self.end_headers()
                if method != "HEAD":
                    self.wfile.write(raw)

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _H)
        port = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{port}"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


@pytest.fixture
def site_factory():
    sites: list[EphemeralSite] = []

    def _make(routes: dict[str, Any]) -> EphemeralSite:
        def handler(path: str, qs: dict[str, list[str]], hdrs: dict[str, str], method: str):
            val = routes.get(path)
            if callable(val):
                return val(qs, hdrs, method)
            if isinstance(val, tuple):
                return val
            if isinstance(val, str):
                return 200, "text/html; charset=utf-8", val, {}
            return 404, "text/plain", "not found", {}

        s = EphemeralSite(handler)
        s.start()
        sites.append(s)
        return s

    yield _make
    for s in sites:
        s.stop()


@pytest.fixture(autouse=True)
def _disable_live_llm_in_tests(monkeypatch):
    """Keep tests offline and quota-free even when .env sets ENABLE_LLM=1."""
    from engine.config import settings
    from engine.llm import reset_llm_state

    monkeypatch.setattr(settings, "enable_llm", False)
    reset_llm_state()
