# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import AsyncMock

from vllm_ascend.models.mistral5.serving import NanoTextRoutes, NanoVisionRoutes


class TestNanoTextRoutes(unittest.IsolatedAsyncioTestCase):
    async def test_forward_without_consuming_body_or_stream(self):
        app, receive, send = AsyncMock(), AsyncMock(), AsyncMock()
        middleware = NanoTextRoutes(app)
        for scope in (
            {"type": "lifespan"},
            {"type": "http", "method": "GET", "path": "/metrics", "headers": []},
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": [(b"content-length", b"2097152")],
            },
        ):
            with self.subTest(scope=scope):
                await middleware(scope, receive, send)
                app.assert_awaited_once_with(scope, receive, send)
                receive.assert_not_awaited()
                send.assert_not_awaited()
                app.reset_mock()

    async def test_reject_before_dispatch(self):
        app, receive, send = AsyncMock(), AsyncMock(), AsyncMock()
        middleware = NanoTextRoutes(app)
        path = "/v1/completions"
        for method, route, headers, status in (
            ("POST", "/invocations", [], 404),
            ("POST", "/v1/responses", [], 404),
            ("GET", path, [], 404),
            ("OPTIONS", path, [], 404),
            ("POST", path, [], 411),
            ("POST", path, [(b"transfer-encoding", b"chunked"), (b"content-length", b"3")], 411),
            ("POST", path, [(b"content-length", b"3")] * 2, 400),
            ("POST", path, [(b"content-length", b"-1")], 400),
            ("POST", path, [(b"content-length", b"2097153")], 413),
            ("POST", path, [(b"content-encoding", b"gzip")], 415),
        ):
            with self.subTest(status=status, headers=headers, route=route):
                await middleware({"type": "http", "method": method, "path": route, "headers": headers}, receive, send)
                self.assertEqual(send.await_args_list[0].args[0]["status"], status)
                send.reset_mock()
        await middleware({"type": "websocket"}, receive, send)
        send.assert_awaited_once_with({"type": "websocket.close", "code": 1008})
        app.assert_not_awaited()
        receive.assert_not_awaited()

    async def test_vision_route_allows_image_sized_body(self):
        app, receive, send = AsyncMock(), AsyncMock(), AsyncMock()
        middleware = NanoVisionRoutes(app)
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"content-length", str(middleware.max_request_bytes).encode())],
        }
        await middleware(scope, receive, send)
        app.assert_awaited_once_with(scope, receive, send)
        receive.assert_not_awaited()
        send.assert_not_awaited()
        app.reset_mock()
        scope["headers"] = [(b"content-length", str(middleware.max_request_bytes + 1).encode())]
        await middleware(scope, receive, send)
        self.assertEqual(send.await_args_list[0].args[0]["status"], 413)
        app.assert_not_awaited()
