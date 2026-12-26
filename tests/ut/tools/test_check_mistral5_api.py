# SPDX-License-Identifier: Apache-2.0
"""Regression cases for the offline verdicts of the loopback API probe."""

import importlib.util
import json
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_SPEC = importlib.util.spec_from_file_location(
    "check_mistral5_api", Path(__file__).resolve().parents[3] / "benchmarks" / "check_mistral5_api.py"
)
assert _SPEC is not None and _SPEC.loader is not None
api = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(api)


def stream(*events, done=True):
    response = MagicMock()
    response.__enter__.return_value = response
    response.headers = {"Content-Type": "text/event-stream; charset=utf-8", "x-request-id": "id"}
    response.status_code = 200
    lines = [b"data: " + json.dumps(event).encode() for event in events]
    if done:
        lines.append(b"data: [DONE]")
    response.iter_lines.return_value = lines
    return response


class TestNanoApiProbe(unittest.TestCase):
    def test_stream_must_end_and_match_reasoning_policy(self):
        visible = {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]}
        usage = {"usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5}}
        hidden = {"choices": [{"delta": {"reasoning": "private-marker"}}]}
        for response, include, ok in (
            (stream(hidden, visible, usage), True, True),
            (stream(hidden, visible, usage), False, False),
            (stream(visible, usage, done=False), False, False),
            (stream(visible, usage, {"error": {"message": "private-marker"}}), False, False),
            (stream(visible, {"usage": {**usage["usage"], "total_tokens": 6}}), False, False),
        ):
            with self.subTest(include=include, ok=ok):
                probe = api.Probe(MagicMock(), 8000)
                probe.session.request.return_value = response
                probe.run("stream", probe.streaming, include)
                self.assertEqual(probe.checks["stream"]["ok"], ok)
                self.assertNotIn("private-marker", json.dumps(probe.checks))

    def test_disconnect_must_end_early_even_when_abort_is_not_counted(self):
        event = {"choices": [{"text": "chunk"}]}
        before = dict(aborts=0, finished=4, generated=100)
        live = dict(running=1, kv=0.01, generated=109)
        for aborts, finishes, generated, subsequent, ok in (
            (0, 0, 9, 20, True),
            (1, 1, 9, 20, True),
            (0, 1, 9, 20, False),
            (0, 0, 4096, 20, False),
            (1, 1, 9, 30, False),
        ):
            with self.subTest(aborts=aborts, finishes=finishes, generated=generated, subsequent=subsequent):
                probe = api.Probe(MagicMock(), 8000)
                probe.session.request.return_value = stream(*[event] * 4, done=False)
                after = dict(aborts=aborts, finished=4 + finishes, generated=100 + generated)
                recovered = dict(generated=after["generated"] + subsequent)
                with (
                    patch.object(probe, "idle", side_effect=[before, after, recovered]),
                    patch.object(probe, "snapshot", return_value=live),
                    patch.object(probe, "chat", return_value=({"content": "42"}, {"completion_tokens": 20})),
                ):
                    probe.run("disconnect", probe.cancel)
                self.assertEqual(probe.checks["disconnect"]["ok"], ok)

    def test_failed_anonymous_probe_never_sends_real_credential(self):
        probe = api.Probe(MagicMock(), 8000)
        probe.session.headers = {}
        probe.session.request.return_value.status_code = 200
        probe.exercise("private-marker", cancel=False, guards=True)
        self.assertFalse(probe.checks["anonymous"]["ok"])
        self.assertNotIn("Authorization", probe.session.headers)
        self.assertNotIn("private-marker", str(probe.session.request.call_args_list))
