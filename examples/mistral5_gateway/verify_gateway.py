#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the loopback Nano gateway from the host where it runs.

Run this script on the gateway host (for a remote host, execute it there over
SSH; do not copy the API key to another machine). The key is read into memory
from a local file, never accepted on the command line, never exported to the
environment and never printed. Request bodies are never printed or logged.
The TLS certificate is always verified against ``--ca-file``.

``--mock-upstream PORT`` starts a throwaway backend on that loopback port with
a generated fake key, so the gateway can be exercised without the Nano service
or an NPU.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import secrets
import ssl
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BODY = 2 * 1024 * 1024
MAX_KEY_BYTES = 512


class CheckFailure(RuntimeError):
    pass


class MockBackend(BaseHTTPRequestHandler):
    token = ""
    model = "nemochonk-nano"

    def _send(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        return self.headers.get("Authorization") == f"Bearer {self.token}"

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        elif self.path == "/v1/models":
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
            else:
                self._send(200, {"data": [{"id": self.model}]})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self._send(404, {"error": "not found"})
        elif not self._authorized():
            self._send(401, {"error": "unauthorized"})
        else:
            self._send(200, {"choices": [{"finish_reason": "stop", "message": {"content": "42"}}]})

    def log_message(self, *args):
        pass


class _MockServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _start_mock(port: int, model: str) -> tuple[_MockServer, str]:
    token = secrets.token_hex(32)
    MockBackend.token = token
    MockBackend.model = model
    server = _MockServer(("127.0.0.1", port), MockBackend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, token


def _tls_context(ca_file: str) -> ssl.SSLContext:
    path = Path(ca_file)
    if not path.is_file():
        raise CheckFailure(f"CA/certificate file not found: {path}")
    context = ssl.create_default_context(cafile=str(path))
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _request(
    port: int,
    method: str,
    path: str,
    *,
    context: ssl.SSLContext,
    authorization: str | None = None,
    body: bytes | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes]:
    connection = http.client.HTTPSConnection("127.0.0.1", port, timeout=timeout, context=context)
    headers = {}
    if authorization is not None:
        headers["Authorization"] = authorization
    if body is not None:
        headers["Content-Type"] = "application/json"
        headers["Content-Length"] = str(len(body))
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        return response.status, response.read()
    except ssl.SSLCertVerificationError as error:
        raise CheckFailure("TLS certificate verification failed") from error
    except ssl.SSLError as error:
        raise CheckFailure("TLS handshake failed") from error
    except (OSError, http.client.HTTPException) as error:
        raise CheckFailure(f"{method} path failed at the transport layer: {type(error).__name__}") from error
    finally:
        connection.close()


def _expect(status: int, expected: int, label: str) -> None:
    if status != expected:
        raise CheckFailure(f"{label}: expected HTTP {expected}, got {status}")
    print(f"PASS {label}: HTTP {status}")


def _read_key(path: str) -> str:
    try:
        info = os.lstat(path)
    except OSError as error:
        raise CheckFailure("could not stat the local API key file") from error
    if not stat.S_ISREG(info.st_mode):
        raise CheckFailure("API key path must be a regular file")
    if info.st_uid != os.geteuid():
        raise CheckFailure("API key file must be owned by the current user")
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise CheckFailure("API key file must not be accessible by group or others")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as error:
        raise CheckFailure("could not open the local API key file") from error
    try:
        opened = os.fstat(fd)
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_uid != os.geteuid()
            or stat.S_IMODE(opened.st_mode) & 0o077
            or opened.st_ino != info.st_ino
            or opened.st_dev != info.st_dev
        ):
            raise CheckFailure("API key file changed while being opened")
        chunks = []
        remaining = MAX_KEY_BYTES + 2
        while remaining > 0:
            chunk = os.read(fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
    except OSError as error:
        raise CheckFailure("could not read the local API key file") from error
    finally:
        os.close(fd)
    raw = raw.removesuffix(b"\n")
    if len(raw) > MAX_KEY_BYTES:
        raise CheckFailure("API key is too long")
    if not raw:
        raise CheckFailure("API key file is empty")
    try:
        key = raw.decode("ascii")
    except UnicodeDecodeError as error:
        raise CheckFailure("API key must be printable ASCII") from error
    if any(ord(char) < 0x21 or ord(char) > 0x7E for char in key):
        raise CheckFailure("API key must be printable ASCII without whitespace")
    return key


def _check_redirect(redirect_port: int, port: int) -> None:
    connection = http.client.HTTPConnection("127.0.0.1", redirect_port, timeout=10)
    try:
        connection.request("GET", "/v1/models?probe=1")
        response = connection.getresponse()
        response.read()
        location = response.getheader("Location")
        status = response.status
    except (OSError, http.client.HTTPException) as error:
        raise CheckFailure(f"plaintext redirect failed at the transport layer: {type(error).__name__}") from error
    finally:
        connection.close()
    expected = f"https://127.0.0.1:{port}/v1/models?probe=1"
    if status != 308 or location != expected:
        raise CheckFailure(f"plaintext redirect: expected HTTP 308 to {expected}, got HTTP {status}")
    print("PASS plaintext redirect: HTTP 308")


def _check_rate_limit(port: int, context: ssl.SSLContext) -> None:
    fake = secrets.token_hex(32)
    variants = [
        f"Bearer {fake}",
        f"bearer {fake}",
        f"BEARER {fake}",
        f"Bearer  {fake}",
        f"Bearer\t{fake}",
    ]

    def burst(authorization):
        try:
            status, _ = _request(port, "GET", "/v1/models", context=context, authorization=authorization)
            return status
        except CheckFailure:
            return 0

    headers = [variant for variant in variants for _ in range(6)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(headers)) as pool:
        statuses = list(pool.map(burst, headers))
    if 401 not in statuses or not set(statuses) <= {401, 429}:
        raise CheckFailure("per-credential rate limit: expected only authentication and rate-limit refusals")
    if 429 not in statuses:
        raise CheckFailure("per-credential rate limit: HTTP 429 was not observed across header variants")

    repeated = [f"bearer {fake}"] * 4
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(repeated)) as pool:
        repeated_statuses = list(pool.map(burst, repeated))
    if 429 not in repeated_statuses or not set(repeated_statuses) <= {401, 429}:
        raise CheckFailure("per-credential rate limit: case/whitespace variant reached a separate bucket")
    print("PASS per-credential rate limit: header variants share one bucket (HTTP 429)")


def _run_checks(port: int, redirect_port: int, key: str, model: str, ca_file: str) -> None:
    context = _tls_context(ca_file)
    _check_redirect(redirect_port, port)

    status, _ = _request(port, "GET", "/v1/embeddings", context=context)
    _expect(status, 404, "disallowed route")

    for probe in ("/health", "/metrics"):
        status, _ = _request(port, "GET", probe, context=context)
        _expect(status, 404, f"blocked backend probe {probe}")

    status, _ = _request(port, "GET", "/v1/models", context=context)
    _expect(status, 401, "missing API key")

    big = b'{"model":"' + model.encode() + b'","prompt":"' + b"a" * (MAX_BODY + 1024) + b'"}'
    status, _ = _request(port, "POST", "/v1/chat/completions", context=context, body=big, timeout=60)
    _expect(status, 413, "oversized request")

    rejected = {
        "unknown field": ("/v1/chat/completions", {"model": model, "messages": [], "top_p": 0.9}),
        "n != 1": ("/v1/chat/completions", {"model": model, "messages": [], "n": 2}),
        "route field mismatch": ("/v1/completions", {"model": model, "messages": []}),
    }
    for label, (path, payload) in rejected.items():
        status, _ = _request(
            port,
            "POST",
            path,
            context=context,
            body=json.dumps(payload).encode(),
        )
        _expect(status, 400, label)

    status, body = _request(port, "GET", "/v1/models", context=context, authorization=f"Bearer {key}")
    _expect(status, 200, "normal request")
    try:
        ids = [item["id"] for item in json.loads(body)["data"]]
    except (ValueError, TypeError, KeyError):
        raise CheckFailure("normal request: malformed model list") from None
    if ids != [model]:
        raise CheckFailure("normal request: expected model id was not returned")

    _check_rate_limit(port, context)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18443, help="gateway HTTPS loopback port")
    parser.add_argument("--redirect-port", type=int, default=18444, help="gateway plaintext loopback port")
    parser.add_argument("--key-file", help="local API key file on this host")
    parser.add_argument(
        "--ca-file",
        default=str(Path(__file__).resolve().parent / "tls" / "gateway.crt"),
        help="certificate to verify the gateway TLS listener against",
    )
    parser.add_argument("--model", default="nemochonk-nano")
    parser.add_argument(
        "--mock-upstream",
        type=int,
        metavar="PORT",
        help="start a throwaway backend on this loopback port and use a generated fake key",
    )
    args = parser.parse_args()

    mock_server = None
    try:
        if args.mock_upstream is not None:
            if args.key_file:
                raise CheckFailure("--key-file cannot be combined with --mock-upstream")
            mock_server, key = _start_mock(args.mock_upstream, args.model)
        else:
            if not args.key_file:
                raise CheckFailure("choose --key-file or --mock-upstream")
            key = _read_key(args.key_file)
        _run_checks(args.port, args.redirect_port, key, args.model, args.ca_file)
        print("gateway verification passed")
        return 0
    except CheckFailure as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    finally:
        if mock_server is not None:
            mock_server.shutdown()
            mock_server.server_close()


if __name__ == "__main__":
    raise SystemExit(main())
