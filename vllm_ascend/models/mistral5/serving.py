# SPDX-License-Identifier: Apache-2.0
"""Opt-in route policy for the loopback Nano example, not a public gateway."""

from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

_ROUTES = frozenset(
    {
        ("GET", "/health"),
        ("GET", "/metrics"),
        ("GET", "/v1/models"),
        ("POST", "/v1/completions"),
        ("POST", "/v1/chat/completions"),
    }
)
_MAX_BYTES = 2 * 1024 * 1024
_VISION_MAX_BYTES = 64 * 1024 * 1024


def _reject(scope: Scope, max_bytes: int) -> JSONResponse | None:
    if (scope["method"], scope["path"]) not in _ROUTES:
        return JSONResponse({"error": "Not found"}, status_code=404)
    # Uvicorn enforces framing. Require a known request size before accepting
    # any body; do not buffer or wrap the receive channel (SSE disconnects).
    headers = Headers(scope=scope)
    if "content-encoding" in headers:
        return JSONResponse({"error": "Expected an uncompressed request"}, status_code=415)
    sizes = headers.getlist("content-length")
    if "transfer-encoding" in headers or (not sizes and scope["method"] == "POST"):
        return JSONResponse({"error": "Content-Length required"}, status_code=411)
    if sizes:
        size = sizes[0]
        if len(sizes) != 1 or not size.isascii() or not size.isdecimal():
            return JSONResponse({"error": "Invalid Content-Length"}, status_code=400)
        if len(size) > 10 or int(size) > max_bytes:
            return JSONResponse({"error": "Request too large"}, status_code=413)
    return None


class NanoTextRoutes:
    """Leave authentication of the three /v1 endpoints to vLLM's API key middleware."""

    max_request_bytes = _MAX_BYTES

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] == "http" and (rejection := _reject(scope, self.max_request_bytes)) is not None:
            await rejection(scope, receive, send)
            return
        await self.app(scope, receive, send)


class NanoVisionRoutes(NanoTextRoutes):
    """Same route policy as NanoTextRoutes with room for base64 image payloads."""

    max_request_bytes = _VISION_MAX_BYTES
