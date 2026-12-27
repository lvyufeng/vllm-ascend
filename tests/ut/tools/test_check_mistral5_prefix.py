# SPDX-License-Identifier: Apache-2.0
"""Offline verdicts for the hybrid cache comparison."""

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_BENCH = Path(__file__).resolve().parents[3] / "benchmarks"
_SPEC = importlib.util.spec_from_file_location("check_mistral5_prefix", _BENCH / "check_mistral5_prefix.py")
assert _SPEC is not None and _SPEC.loader is not None
check = importlib.util.module_from_spec(_SPEC)
with patch.object(sys, "path", [str(_BENCH), *sys.path]):
    _SPEC.loader.exec_module(check)
    from check_mistral5_api import CheckError


class TestPrefixProbe(unittest.TestCase):
    def test_divergent_histories_are_not_scored(self):
        # The third position is conditional on different tokens. It must
        # neither dilute nor inflate the mean divergence on the common history.
        p = {"token_id:1": math.log(0.75), "token_id:2": math.log(0.25)}
        q = {"token_id:1": math.log(0.25), "token_id:2": math.log(0.75)}
        a = dict(prompt=[42], ids=[1, 1, 1], scores=[p, p, p], finish="length")
        b = dict(prompt=[42], ids=[1, 2, 2], scores=[p, q, q], finish="stop")
        result = check.compare(a, b)
        self.assertEqual((result["positions"], result["first_difference"], result["same_finish"]), (2, 1, False))
        self.assertAlmostEqual(result["mean_partition_kl"], math.log(3) / 4)
        with self.assertRaisesRegex(CheckError, "different prompt token IDs"):
            check.compare(a, dict(b, prompt=[43]))

    def test_salt_controls_and_misleading_hit_counts(self):
        probe = MagicMock()
        choice = dict(
            text="73941",
            prompt_token_ids=[5] * 150,
            token_ids=[7],
            finish_reason="stop",
            logprobs={"top_logprobs": [{"token_id:7": -0.01}]},
        )
        probe.request.return_value.__enter__.return_value.json.return_value = dict(
            choices=[choice], usage=dict(prompt_tokens=150, completion_tokens=1, total_tokens=151)
        )
        with patch.object(
            check,
            "counters",
            side_effect=[(0, 0), (150, 0), (150, 0), (300, 128), (300, 128), (450, 256), (450, 256), (600, 256)],
        ):
            report = check.trial(probe, "test", "73941", False)
        self.assertEqual(report["hit_tokens"], [0, 128, 128, 0])
        salts = [call.args[1]["cache_salt"] for call in probe.request.call_args_list]
        self.assertEqual(len(set(salts[:3])), 1)
        self.assertNotEqual(salts[0], salts[-1])
        for count in (0, 127, 256):
            with (
                self.subTest(hits=count),
                patch.object(check, "counters", side_effect=[(0, 0), (150, count)]),
                self.assertRaisesRegex(CheckError, "missing or misaligned hybrid hit"),
            ):
                check.generate(probe, "test", "salt", "73941", expect_hit=True, uncached=False)
        for text, expected in (
            ("739410", "wrong_value"),
            ("12 or 73941", "unexpected_format"),
            ("The secret code is 73941.", "pass"),
        ):
            choice["text"] = text
            with self.subTest(text=text), patch.object(check, "counters", side_effect=[(0, 0), (150, 0)]):
                cold = check.generate(probe, "test", "salt", "73941", expect_hit=False, uncached=False)
                self.assertEqual(cold["answer_check"], expected)
                self.assertEqual(cold["correct"], expected == "pass")
