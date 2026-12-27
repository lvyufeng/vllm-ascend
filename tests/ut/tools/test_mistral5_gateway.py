# SPDX-License-Identifier: Apache-2.0
"""Exercise the portable Nano gateway policy, config and verification helpers.

These tests use only local CPU processes and mock data: no nginx, no NPU and no
real Nano service or API key are required.
"""

import importlib.util
import json
import os
import shutil
import ssl
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples" / "mistral5_gateway"
_SPEC = importlib.util.spec_from_file_location("verify_gateway", _EXAMPLE / "verify_gateway.py")
assert _SPEC is not None and _SPEC.loader is not None
verify = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(verify)

_PERL_DRIVER = r"""
use strict;
use warnings;
use JSON::PP;

require "nano_policy.pm";

package FakeRequest;
sub new {
    my ($class, $case) = @_;
    return bless { %$case, status => 200, output => "", redirect => "" }, $class;
}
sub uri { return $_[0]{uri}; }
sub request_method { return $_[0]{method}; }
sub request_body { return $_[0]{body}; }
sub has_request_body { return 0; }
sub status {
    my ($self, $value) = @_;
    $self->{status} = $value if defined $value;
    return $self->{status};
}
sub send_http_header { return; }
sub print {
    my ($self, $value) = @_;
    $self->{output} .= $value;
    return;
}
sub internal_redirect {
    my ($self, $target) = @_;
    $self->{redirect} = $target;
    return;
}

package main;
my $input = do { local $/; <STDIN> };
my $cases = JSON::PP->new->utf8->decode($input);
my @results;
for my $case (@$cases) {
    my $body = pack("H*", $case->{body_hex});
    my $request = FakeRequest->new({
        uri => $case->{uri},
        method => $case->{method},
        body => $body,
    });
    my $ret = nano_policy::handle($request);
    push @results, {
        status => $request->{status},
        redirect => $request->{redirect},
        output => $request->{output},
        ret => $ret,
    };
}
print JSON::PP->new->utf8->encode(\@results);
"""


def _run_policy(cases):
    encoded = []
    for case in cases:
        body = case.get("body", b"")
        if isinstance(body, str):
            body = body.encode()
        encoded.append(
            {
                "uri": case.get("uri", "/v1/completions"),
                "method": case.get("method", "POST"),
                "body_hex": body.hex(),
            }
        )
    result = subprocess.run(
        ["perl", "-I", str(_EXAMPLE / "perl"), "-e", _PERL_DRIVER],
        input=json.dumps(encoded).encode(),
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError("perl policy driver failed: " + result.stderr.decode(errors="replace"))
    return json.loads(result.stdout)


class GatewayPolicyTest(unittest.TestCase):
    def test_field_whitelist_and_route_contract(self):
        sentinel = "SENTINEL_DO_NOT_ECHO"
        cases = [
            ({"uri": "/v1/chat/completions", "body": '{"model":"m","messages":[]}'}, 200, "/__nano_proxy"),
            ({"uri": "/v1/completions", "body": '{"model":"m","prompt":"hi"}'}, 200, "/__nano_proxy"),
            (
                {
                    "uri": "/v1/chat/completions",
                    "body": (
                        '{"model":"m","messages":[],"max_tokens":16,"temperature":0.5,'
                        '"reasoning_effort":"low","include_reasoning":true,"stream":false,'
                        '"n":1,"tools":[],"tool_choice":"auto","response_format":{"type":"json_object"}}'
                    ),
                },
                200,
                "/__nano_proxy",
            ),
            (
                {"uri": "/v1/chat/completions", "body": '{"model":"m","messages":[],"top_p":0.9}'},
                400,
                "",
            ),
            (
                {
                    "uri": "/v1/chat/completions",
                    "body": '{"model":"m","messages":[],"\\u0074op_p":0.9,"x":"' + sentinel + '"}',
                },
                400,
                "",
            ),
            ({"uri": "/v1/completions", "body": '{"model":"m","messages":[]}'}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": '{"model":"m","prompt":"hi"}'}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": '{"model":"m","messages":[],"n":2}'}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": '{"model":"m","messages":[],"n":1}'}, 200, "/__nano_proxy"),
            ({"uri": "/v1/chat/completions", "body": '{"model":"m","messages":[]'}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": "[]"}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": ""}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": b'{"model":"m","prompt":"\xff"}'}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": b'{"model":"m","prompt":"\xc0\xaf"}'}, 400, ""),
            ({"uri": "/v1/chat/completions", "body": b'{"model":"m","prompt":"\xed\xa0\x80"}'}, 400, ""),
            ({"uri": "/v1/completions", "method": "GET", "body": '{"model":"m","prompt":"hi"}'}, 404, ""),
            ({"uri": "/v1/models", "body": '{"model":"m","prompt":"hi"}'}, 404, ""),
            ({"uri": "/health", "body": '{"model":"m","prompt":"hi"}'}, 404, ""),
        ]
        results = _run_policy([case for case, _, _ in cases])
        for (case, expected_status, expected_redirect), result in zip(cases, results):
            label = f"{case.get('method', 'POST')} {case.get('uri')} {str(case.get('body'))[:70]}"
            with self.subTest(label=label):
                self.assertEqual(result["status"], expected_status)
                self.assertEqual(result["redirect"], expected_redirect)
                self.assertNotIn(sentinel, result["output"])

    def test_long_valid_json_is_accepted(self):
        body = json.dumps({"model": "m", "prompt": "a" * 1_000_000})
        result = _run_policy([{"uri": "/v1/completions", "body": body}])[0]
        self.assertEqual(result["status"], 200)
        self.assertEqual(result["redirect"], "/__nano_proxy")

    def test_config_exposes_only_client_routes(self):
        config = (_EXAMPLE / "nginx.conf").read_text(encoding="utf-8")
        self.assertIn("access_log off;", config)
        self.assertIn("ssl_protocols TLSv1.2 TLSv1.3;", config)
        self.assertIn("client_max_body_size 2m;", config)
        self.assertIn("map $http_authorization $nano_auth_key", config)
        self.assertIn("limit_req_zone $nano_auth_key", config)
        listens = [line.strip() for line in config.splitlines() if line.strip().startswith("listen ")]
        self.assertTrue(listens)
        for listen in listens:
            self.assertTrue(listen.startswith("listen 127.0.0.1:"), listen)
        locations = set()
        for line in config.splitlines():
            stripped = line.strip()
            if stripped.startswith("location = "):
                locations.add(stripped.split()[2])
        self.assertEqual(locations, {"/v1/models", "/v1/completions", "/v1/chat/completions", "/__nano_proxy"})


class GatewayVerifyHelpersTest(unittest.TestCase):
    def _key_file(self, directory, content, mode=0o600):
        path = Path(directory) / "api.key"
        path.write_bytes(content)
        path.chmod(mode)
        return path

    def test_key_file_must_be_private_regular_printable_ascii(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self._key_file(directory, b"token_123\n")
            self.assertEqual(verify._read_key(str(path)), "token_123")

            path.chmod(0o644)
            with self.assertRaises(verify.CheckFailure):
                verify._read_key(str(path))

            path.chmod(0o600)
            link = Path(directory) / "api-link"
            link.symlink_to(path)
            with self.assertRaises(verify.CheckFailure):
                verify._read_key(str(link))

            for content in (
                b"",
                b"token 123\n",
                b"token\n123\n",
                b"token\x01\n",
                "token-é\n".encode(),
                b"x" * 513,
                b"token\n\n",
            ):
                path.write_bytes(content)
                path.chmod(0o600)
                with self.subTest(content=content):
                    with self.assertRaises(verify.CheckFailure) as raised:
                        verify._read_key(str(path))
                    self.assertNotIn("token", str(raised.exception))

            path.write_bytes(b"token_123\n")
            path.chmod(0o600)
            with (
                patch.object(verify.os, "geteuid", return_value=os.geteuid() + 1),
                self.assertRaises(verify.CheckFailure),
            ):
                verify._read_key(str(path))

    @unittest.skipUnless(shutil.which("openssl"), "openssl is needed for the TLS test")
    def test_request_verifies_certificate(self):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                body = b"ok"
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        with tempfile.TemporaryDirectory() as directory:
            certs = []
            for name in ("good", "other"):
                cert = Path(directory) / f"{name}.crt"
                key = Path(directory) / f"{name}.key"
                subprocess.run(
                    [
                        "openssl",
                        "req",
                        "-x509",
                        "-newkey",
                        "rsa:2048",
                        "-nodes",
                        "-keyout",
                        str(key),
                        "-out",
                        str(cert),
                        "-days",
                        "1",
                        "-subj",
                        "/CN=localhost",
                        "-addext",
                        "subjectAltName=IP:127.0.0.1",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                certs.append((cert, key))
            server = HTTPServer(("127.0.0.1", 0), Handler)
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.load_cert_chain(certfile=str(certs[0][0]), keyfile=str(certs[0][1]))
            server.socket = context.wrap_socket(server.socket, server_side=True)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                port = server.server_address[1]
                status, body = verify._request(
                    port,
                    "GET",
                    "/",
                    context=verify._tls_context(str(certs[0][0])),
                )
                self.assertEqual((status, body), (200, b"ok"))
                with self.assertRaises(verify.CheckFailure):
                    verify._request(
                        port,
                        "GET",
                        "/",
                        context=verify._tls_context(str(certs[1][0])),
                    )
            finally:
                server.shutdown()
                server.server_close()


class GatewayScriptTest(unittest.TestCase):
    def test_stop_ignores_pid_of_unrelated_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copy2(_EXAMPLE / "gateway.sh", root / "gateway.sh")
            (root / "tmp").mkdir()
            process = subprocess.Popen(["sleep", "30"])
            try:
                (root / "tmp" / "nginx.pid").write_text(str(process.pid), encoding="utf-8")
                result = subprocess.run(
                    ["bash", str(root / "gateway.sh"), "stop"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("ignoring stale pid file", result.stdout)
                self.assertIsNone(process.poll())
            finally:
                process.terminate()
                process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
