# SPDX-License-Identifier: Apache-2.0
import importlib.util
import json
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_mistral5_serving", Path(__file__).resolve().parents[3] / "benchmarks" / "benchmark_mistral5_serving.py"
)
assert _SPEC is not None and _SPEC.loader is not None
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


async def _response(*events):
    for event in events:
        yield b"data: " + json.dumps(event).encode()
    yield b"data: [DONE]"


async def _read(*events):
    stream = SimpleNamespace(content=_response(*events))
    return await bench.read_stream(stream, time.perf_counter(), {"prompt": "needle"}, "73941")


class TestServingBenchmark(unittest.IsolatedAsyncioTestCase):
    async def test_first_answer_only(self):
        for text, ok in (
            (" 73941\nQuestion:", True),
            ("The secret code is 73941.", True),
            ("The secret code is", False),
            ("739410", False),
            ("99999\n73941", False),
            ("99999 or 73941", False),
        ):
            with self.subTest(text=text):
                result = await _read(
                    {"choices": [{"text": text, "finish_reason": "stop"}]},
                    {"usage": {"prompt_tokens": 130020, "completion_tokens": 9}},
                )
                self.assertEqual(result["correct"], ok)
                self.assertEqual(result["output"], 9)

    async def test_only_verified_pre_token_refusals_are_expected(self):
        busy = {"error": {"code": 503}}
        refused = await _read(busy)
        partial = await _read({"choices": [{"text": "7"}]}, busy)
        self.assertEqual(refused, {"error": "stream_503"})
        self.assertEqual(partial, {"error": "stream_error"})
        report = {"completed": 1, "incorrect": 0, "errors": {"stream_503": 1}, "counters": {}}
        self.assertFalse(bench.validated(report, True))
        report["counters"]["admission_rejections_total"] = 1
        self.assertTrue(bench.validated(report, True))
        self.assertFalse(bench.validated(report, False))
        self.assertFalse(bench.validated({**report, "errors": {"stream_error": 1}}, True))
        self.assertFalse(bench.validated({**report, "completed": 0}, True))
