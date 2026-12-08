"""Reject HTTP requests whose Host header is not a loopback name on this port.

DNS rebinding points a foreign name at 127.0.0.1 and sends that foreign name
in Host. This check is defense in depth after the process has already refused
to bind anything except loopback. It does not make a public or wildcard
socket safe. ``X-Forwarded-Host`` is ignored.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, MutableMapping
from html import escape

from football_ai.web.local_auth import host_header_allowed

Scope = MutableMapping[str, object]
Message = MutableMapping[str, object]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]

BAD_HOST_MESSAGE = "主机名不被允许。请用本次启动的本机地址和端口打开工作台。"


class HostGuardMiddleware:
    """ASGI middleware. Lifespan and websocket scopes are passed through."""

    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]], bind_host: str, port: int) -> None:
        self.app = app
        self.bind_host = bind_host
        self.port = port

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        header = _header(scope, b"host")
        if host_header_allowed(header, bind_host=self.bind_host, port=self.port):
            await self.app(scope, receive, send)
            return
        path = scope.get("path")
        body, content_type = _rejection(path if isinstance(path, str) else "")
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [
                    (b"content-type", content_type),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def _header(scope: Scope, name: bytes) -> str | None:
    headers = scope.get("headers")
    if not isinstance(headers, list):
        return None
    for key, value in headers:
        if key == name and isinstance(value, (bytes, bytearray)):
            try:
                return value.decode("latin-1")
            except UnicodeError:
                return None
    return None


def _rejection(path: str) -> tuple[bytes, bytes]:
    if path.startswith("/api/"):
        payload = {"ok": False, "error": "bad_host", "message": BAD_HOST_MESSAGE}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        return body, b"application/json; charset=utf-8"
    safe = escape(BAD_HOST_MESSAGE, quote=True)
    html = (
        "<!DOCTYPE html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\">"
        "<title>拒绝访问</title></head><body><h1>拒绝访问</h1>"
        f"<p data-error=\"bad_host\">{safe}</p></body></html>"
    )
    return html.encode("utf-8"), b"text/html; charset=utf-8"
