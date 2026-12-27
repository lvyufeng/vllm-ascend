# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

_BENCH = Path(__file__).resolve().parents[3] / "benchmarks"
_SPEC = importlib.util.spec_from_file_location("check_mistral5_vision", _BENCH / "check_mistral5_vision.py")
assert _SPEC is not None and _SPEC.loader is not None
vision = importlib.util.module_from_spec(_SPEC)
with patch.object(sys, "path", [str(_BENCH), *sys.path]):
    _SPEC.loader.exec_module(vision)


class TestVisionProbe(unittest.TestCase):
    def test_repeat_needs_real_hit_and_visible_answer(self):
        probe = MagicMock()
        uri = vision.square(224, "red")
        for text, count, hits, tokens, repeat, ok in (
            ("Red.", 1, 0, 95, False, True),
            ("red", 1, 1, 95, True, True),
            ("red", 1, 0, 95, True, False),
            ("red", 2, 1, 95, True, False),
            ("red", 1, 1, 50, True, False),
            ("blue", 1, 1, 95, True, False),
            (None, 1, 1, 95, True, False),
        ):
            probe.chat.return_value = ({"content": text, "reasoning": "red"}, {"prompt_tokens": tokens})
            with (
                self.subTest(text=text, count=count, hits=hits, tokens=tokens, repeat=repeat),
                patch.object(vision, "counters", side_effect=[(3, 2), (3 + count, 2 + hits)]),
            ):
                report = vision.check_image(probe, uri, "red", 224, repeat)
                self.assertEqual(vision.validated(report), ok)
                self.assertNotIn(uri, str(report))
