# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for benchmarks/eval_mistral5_w8a8.py."""

from __future__ import annotations

import importlib.util
import json
import math
import stat
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

_EVAL_PATH = Path(__file__).resolve().parents[3] / "benchmarks" / "eval_mistral5_w8a8.py"
_SPEC = importlib.util.spec_from_file_location("eval_mistral5_w8a8", _EVAL_PATH)
assert _SPEC is not None and _SPEC.loader is not None
ev = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = ev
_SPEC.loader.exec_module(ev)


def _resp(payload):
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)


def _session(*responses):
    pending = list(responses)
    calls = []

    def call(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return pending.pop(0)

    return SimpleNamespace(
        calls=calls,
        headers={},
        get=lambda url, **kwargs: call("GET", url, **kwargs),
        post=lambda url, **kwargs: call("POST", url, **kwargs),
    )


def _args(**overrides):
    values = dict(base_url="http://127.0.0.1:8000", model="model", top_k=2, max_tokens=16, workers=1)
    values.update(headers={}, api_key_file=None, gsm8k=None, limit=None)
    return SimpleNamespace(**{**values, **overrides})


_DEFAULT_DOCS = [{"ids": [1, 2], "scores": [{"2": -0.5, "3": -1.0}]}]


def _snapshot(*, top_k=2, docs=None, gsm8k=None, gsm8k_id="same"):
    snapshot = {"model": "model", "top_k": top_k, "docs": docs or _DEFAULT_DOCS}
    if gsm8k is not None:
        snapshot.update(gsm8k=gsm8k, gsm8k_id=gsm8k_id, gsm8k_seconds=0.1)
    return snapshot


def _completion(ids, *rows):
    return _resp({"choices": [{"prompt_token_ids": ids, "prompt_logprobs": [None, *rows]}]})


def _row(logprobs):
    return {key: {"logprob": value} for key, value in logprobs.items()}


def test_score_text_uses_actual_token_and_rejects_bad_rows():
    good = _session(_completion([1, 2, 3], _row({"2": -0.5, "3": -1.0}), _row({"3": -0.25, "4": -2.0})))
    result = ev.score_text(good, _args(), "hello")
    assert result["scores"] == [{"2": -0.5, "3": -1.0}, {"3": -0.25, "4": -2.0}]
    assert good.calls[0][2]["allow_redirects"] is False
    # A token outside the top two is returned as an extra candidate.
    rare = _session(_completion([1, 9], _row({"2": -0.6, "3": -1.0, "9": -5.0})))
    doc = ev.score_text(rare, _args(), "tail")
    assert ev.summary(_snapshot(docs=[doc]))["mean_nll"] == 5.0

    bad_cases = (
        ([1, 2], [None, _row({"3": -0.5, "4": -1.0})]),
        ([1, 2], [None, _row({"2": -0.5})]),
        ([1, 2], [None, _row({"2": -0.5, "3": -0.1})]),
        ([1, 2], [None, _row({"2": float("nan"), "3": -1.0})]),
        ([1, 2], [None, {"2": -0.5, "3": -1.0}]),
        ([1, 2, 3], [None, _row({"2": -0.5, "3": -1.0})]),
    )
    for ids, rows in bad_cases:
        with pytest.raises(ValueError):
            ev.score_text(
                _session(_resp({"choices": [{"prompt_token_ids": ids, "prompt_logprobs": rows}]})), _args(), "x"
            )


def test_http_security_private_snapshot_and_key_transport(monkeypatch, tmp_path):
    session = ev._make_session({"Authorization": "Bearer secret"})
    assert session.trust_env is False
    session.close()
    for base_url, has_key, accepted in (
        ("https://example.com", True, True),
        ("http://127.0.0.1:8000", True, True),
        ("http://example.com", False, True),
        ("http://example.com", True, False),
        ("http://user:pass@127.0.0.1:8000", True, False),
        ("http://example.com\\@127.0.0.1", True, False),
    ):
        if accepted:
            ev._validate_base_url(base_url, has_key=has_key)
        else:
            with pytest.raises(ValueError):
                ev._validate_base_url(base_url, has_key=has_key)

    text = tmp_path / "corpus.txt"
    text.write_text("hello\n", encoding="utf-8")
    output = tmp_path / "out.json"
    fake = _session(
        _resp({"data": [{"id": "model", "root": "/root"}]}),
        _completion([1, 2, 3], _row({"2": -0.5, "3": -1.0}), _row({"3": -0.25, "4": -2.0})),
    )
    monkeypatch.setattr(ev, "_make_session", lambda headers=None: nullcontext(fake))
    assert ev.capture(_args(text=text, output=output))["tokens"] == 2
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert all(call[2]["allow_redirects"] is False for call in fake.calls)

    key_file = tmp_path / "key"
    key_file.write_text("secret\n", encoding="utf-8")
    monkeypatch.setattr(ev, "_make_session", lambda headers=None: pytest.fail("HTTP must not start"))
    with pytest.raises(ValueError):
        ev.capture(_args(base_url="http://example.com", text=text, output=tmp_path / "bad.json", api_key_file=key_file))
    assert not (tmp_path / "bad.json").exists()

    solve_session = _session(_resp({"choices": [{"finish_reason": "stop", "message": {"content": "42"}}]}))
    monkeypatch.setattr(ev, "_make_session", lambda headers=None: nullcontext(solve_session))
    assert ev.solve(_args(headers={"Authorization": "Bearer x"}), {"question": "q", "answer": "#### 42"}) == "correct"
    assert solve_session.calls[0][2]["allow_redirects"] is False


def test_partition_kl_and_stable_top1_ties():
    half, quarter, three_quarters = math.log(0.5), math.log(0.25), math.log(0.75)
    assert ev.partition_kl({"1": half, "2": half}, {"1": half, "2": half}) == 0.0
    assert ev.partition_kl({"1": half, "2": half}, {"1": quarter, "2": three_quarters}) == pytest.approx(
        0.5 * math.log(4 / 3)
    )
    # Unshared tokens share one tail bin, so the report is a lower bound, not full KL.
    assert ev.partition_kl({"1": half, "2": half}, {"1": half, "3": half}) == 0.0
    with pytest.raises(ValueError):
        ev.partition_kl({"1": math.log(0.9), "2": math.log(0.9)}, {"1": half, "2": half})

    ref = _snapshot(docs=[{"ids": [1, 2], "scores": [{"2": -1.0, "1": -1.0}]}])
    cand = _snapshot(docs=[{"ids": [1, 2], "scores": [{"1": -1.0, "2": -1.0}]}])
    report = ev.compare(ref, cand)
    assert report["top1_agreement"] == 1.0
    assert report["mean_partition_kl_lower_bound_nats"] == 0.0
    assert "mean_partition_kl_nats" not in report


def test_compare_rejects_mismatched_metadata_and_malformed_rows():
    valid = _snapshot(gsm8k=["correct"])
    cases = (
        _snapshot(docs=valid["docs"] * 2, gsm8k=["correct"]),
        _snapshot(docs=[{"ids": [1, 3], "scores": [{"3": -0.5, "4": -1.0}]}], gsm8k=["correct"]),
        _snapshot(docs=[{"ids": [1, 2], "scores": []}], gsm8k=["correct"]),
        _snapshot(docs=[{"ids": [1, 2], "scores": [{"3": -0.5, "4": -1.0}]}], gsm8k=["correct"]),
        _snapshot(docs=[{"ids": [1, 2], "scores": [{"2": float("nan"), "3": -1.0}]}], gsm8k=["correct"]),
        _snapshot(gsm8k=["correct"], gsm8k_id="other"),
        _snapshot(gsm8k=["correct"], gsm8k_id=""),
        _snapshot(gsm8k=["unknown"]),
        _snapshot(gsm8k=["correct", "wrong"]),
        _snapshot(),
        _snapshot(top_k=1, docs=[{"ids": [1, 2], "scores": [{"2": -0.5}]}], gsm8k=["correct"]),
    )
    for candidate in cases:
        with pytest.raises(ValueError):
            ev.compare(valid, candidate)


def test_gsm_numeric_grading():
    cases = (
        ("42", "42", "correct"),
        ("1,234", "1234", "correct"),
        ("3.50", "3.5", "correct"),
        ("[THINK] 1+1=2 [/THINK]\n42", "42", "correct"),
        ("[THINK] calculation", "42", "invalid"),
        ("42.1", "42", "wrong"),
        ("12,34", "1234", "invalid"),
    )
    for content, expected, outcome in cases:
        assert ev.gsm_result({"finish_reason": "stop", "message": {"content": content}}, expected) == outcome
    assert ev.gsm_result({"finish_reason": "length", "message": {"content": "42"}}, "42") == "truncated"
    with pytest.raises(ValueError):
        ev.gsm_result({"finish_reason": "content_filter", "message": {"content": "42"}}, "42")


def test_thresholds_default_to_report_and_gate_nonzero(tmp_path):
    reference = tmp_path / "reference.json"
    candidate = tmp_path / "candidate.json"
    reference.write_text(json.dumps(_snapshot(gsm8k=["correct"])), encoding="utf-8")
    candidate.write_text(
        json.dumps(_snapshot(docs=[{"ids": [1, 2], "scores": [{"2": -2.0, "3": -0.5}]}], gsm8k=["wrong"])),
        encoding="utf-8",
    )
    commands = (
        (["compare", str(reference), str(candidate)], 0),
        (["compare", str(reference), str(candidate), "--max-ppl-increase", "0.01"], 1),
        (["compare", str(reference), str(candidate), "--max-gsm8k-drop-pp", "1"], 1),
        (["compare", str(reference), str(candidate), "--min-top1", "0.5"], 1),
        (["compare", str(reference), str(candidate), "--max-ppl-increase", "100", "--max-gsm8k-drop-pp", "100"], 0),
    )
    for argv, code in commands:
        if code:
            with pytest.raises(SystemExit) as caught:
                ev.main(argv)
            assert caught.value.code == code
        else:
            ev.main(argv)
