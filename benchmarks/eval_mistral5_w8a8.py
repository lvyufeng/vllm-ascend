# SPDX-License-Identifier: Apache-2.0
"""Compare two sequentially served Nano checkpoints on the same inputs.

Use ``capture result.json --text corpus.txt --gsm8k test.jsonl`` once per
checkpoint, then ``compare reference.json candidate.json``. Each nonempty
text line starts a new context. Snapshots contain token IDs (recoverable
text): use public or approved data, and keep them private. No generated
reasoning or answers are written to the snapshot.

The comparison reports a partition KL lower bound (shared tokens plus one
tail bin), not full-vocabulary KL. Optional threshold flags turn it into a
precision gate; without them the command only reports metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from pathlib import Path
from statistics import fmean
from urllib.parse import urlsplit

import regex as re
import requests

NUMERIC = re.compile(r"-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?")
INSTRUCTION = "\nGive only the final numeric answer, without units or other text."
SNAPSHOT_MODE = 0o600
TAIL_FLOOR = 1e-12


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _make_session(headers: dict | None = None) -> requests.Session:
    """Never inherit proxy/netrc settings from the environment."""
    session = requests.Session()
    session.trust_env = False
    session.headers.update(headers or {})
    return session


def _validate_base_url(base_url: str, *, has_key: bool) -> None:
    parsed = urlsplit(base_url)
    host = parsed.hostname
    if not host or parsed.scheme not in {"http", "https"} or parsed.username is not None or parsed.password is not None:
        raise ValueError("Base URL must be an http(s) URL without credentials")
    if parsed.query or parsed.fragment or "\\" in base_url:
        raise ValueError("Expected a base URL without query parameters or fragments")
    if not has_key or parsed.scheme == "https":
        return
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    _check(loopback, "Refusing to send an API key over HTTP to a non-loopback host; use HTTPS")


def _logprob(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value > 0:
        raise ValueError("Invalid prompt log probabilities")
    return float(value)


def _row(row: object, token: int, top_k: int) -> dict[str, float]:
    if not isinstance(row, dict) or str(token) not in row or len(row) < top_k:
        raise ValueError("Missing actual token or top-k candidates in prompt_logprobs")
    values = {}
    for key, raw in row.items():
        _check(isinstance(key, str) and key.isdecimal() and str(int(key)) == key, "Invalid token ID in prompt_logprobs")
        values[key] = _logprob(raw)
    if math.fsum(math.exp(lp) for lp in values.values()) > 1.0001:
        raise ValueError("Reported token probabilities sum to more than one")
    return values


def _validated_docs(snapshot: dict, name: str) -> tuple[int, list[tuple[list[int], list[dict[str, float]]]]]:
    if not isinstance(snapshot, dict):
        raise ValueError(f"{name} must be a JSON object")
    top_k = snapshot.get("top_k")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError(f"{name} has invalid top-k metadata")
    docs = snapshot.get("docs")
    if not isinstance(docs, list) or not docs:
        raise ValueError(f"{name} has no documents")
    validated = []
    for doc in docs:
        _check(isinstance(doc, dict), f"{name} has an invalid document")
        ids, scores = doc.get("ids"), doc.get("scores")
        valid_ids = (
            isinstance(ids, list)
            and len(ids) >= 2
            and all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids)
        )
        if not valid_ids or not isinstance(scores, list) or len(scores) != len(ids) - 1:
            raise ValueError(f"{name} has invalid or misaligned prompt token IDs and scores")
        validated.append((ids, [_row(row, token, top_k) for token, row in zip(ids[1:], scores, strict=True)]))
    if "gsm8k" in snapshot:
        if not isinstance(snapshot.get("gsm8k_id"), str) or not snapshot["gsm8k_id"]:
            raise ValueError(f"{name} is missing a GSM8K id")
        scores = snapshot["gsm8k"]
        if (
            not isinstance(scores, list)
            or not scores
            or any(result not in ("correct", "wrong", "invalid", "truncated") for result in scores)
        ):
            raise ValueError(f"{name} has an invalid GSM8K score list")
    else:
        _check("gsm8k_id" not in snapshot, f"{name} has a GSM8K id without GSM8K scores")
    return top_k, validated


def score_text(session, args, text: str) -> dict:
    """Score the observed token, not just the tokens in the top-k list."""
    response = session.post(
        f"{args.base_url}/v1/completions",
        json={
            "model": args.model,
            "prompt": text,
            "return_token_ids": True,
            "prompt_logprobs": args.top_k,
            "max_tokens": 1,
            "temperature": 0,
        },
        timeout=180,
        allow_redirects=False,
    )
    response.raise_for_status()
    choice = response.json()["choices"][0]
    ids, rows = choice["prompt_token_ids"], choice["prompt_logprobs"]
    if (
        not isinstance(ids, list)
        or not isinstance(rows, list)
        or len(ids) < 2
        or len(ids) != len(rows)
        or rows[0] is not None
        or any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in ids)
    ):
        raise ValueError("Expected one unscored initial token and one row per subsequent token")
    scores = []
    for token, row in zip(ids[1:], rows[1:], strict=True):
        if not isinstance(row, dict) or any(
            not isinstance(entry, dict) or "logprob" not in entry for entry in row.values()
        ):
            raise ValueError("Missing logprob in prompt_logprobs")
        scores.append(_row({key: entry["logprob"] for key, entry in row.items()}, token, args.top_k))
    return {"ids": ids, "scores": scores}


def gsm_result(choice: dict, expected: str) -> str:
    if choice["finish_reason"] == "length":
        return "truncated"
    if choice["finish_reason"] != "stop":
        raise ValueError(f"Unexpected finish reason: {choice['finish_reason']}")
    text = (choice["message"].get("content") or "").strip()
    # Allow a baseline captured without --reasoning-parser mistral. Never
    # count an intermediate calculation as a final answer.
    if text.startswith("[THINK]"):
        text = text.partition("[/THINK]")[2].strip()
    if not NUMERIC.fullmatch(text):
        return "invalid"
    return "correct" if Decimal(text.replace(",", "")) == Decimal(expected.replace(",", "")) else "wrong"


def solve(args, sample: dict) -> str:
    question = sample["question"]
    _, separator, expected = sample["answer"].rpartition("####")
    if not separator or not NUMERIC.fullmatch(expected.strip()):
        raise ValueError("Expected GSM8K answer ending in '#### number'")
    with _make_session(args.headers) as session:
        response = session.post(
            f"{args.base_url}/v1/chat/completions",
            json={
                "model": args.model,
                "messages": [{"role": "user", "content": question + INSTRUCTION}],
                "reasoning_effort": "low",
                "temperature": 0,
                "max_tokens": args.max_tokens,
            },
            timeout=180,
            allow_redirects=False,
        )
        response.raise_for_status()
        choice = response.json()["choices"][0]
    return gsm_result(choice, expected.strip())


def _write_snapshot(path: Path, snapshot: dict) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, SNAPSHOT_MODE)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        os.fchmod(handle.fileno(), SNAPSHOT_MODE)
        json.dump(snapshot, handle, allow_nan=False, separators=(",", ":"))


def capture(args) -> dict:
    if args.output.exists():
        raise FileExistsError(f"Use a new snapshot path: {args.output}")
    lines = [line for line in args.text.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        raise ValueError("The text corpus is empty")
    headers = {}
    if args.api_key_file:
        key = args.api_key_file.read_text(encoding="utf-8").strip()
        if not key:
            raise ValueError("The API key file is empty")
        headers["Authorization"] = f"Bearer {key}"
    _validate_base_url(args.base_url, has_key=bool(headers))
    args.headers = headers
    with _make_session(headers) as session:
        response = session.get(f"{args.base_url}/v1/models", timeout=10, allow_redirects=False)
        response.raise_for_status()
        model = next(m for m in response.json()["data"] if m["id"] == args.model)
        documents = [score_text(session, args, line) for line in lines]
    snapshot = {"model": model["root"], "top_k": args.top_k, "docs": documents}
    if args.gsm8k:
        samples = [json.loads(line) for line in args.gsm8k.read_text(encoding="utf-8").splitlines() if line.strip()]
        samples = samples[: args.limit]
        if not samples:
            raise ValueError("The GSM8K sample is empty")
        encoded = json.dumps([samples, args.max_tokens, INSTRUCTION], sort_keys=True).encode()
        snapshot["gsm8k_id"] = hashlib.sha256(encoded).hexdigest()
        start = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as pool:
            snapshot["gsm8k"] = list(pool.map(lambda item: solve(args, item), samples))
        snapshot["gsm8k_seconds"] = time.perf_counter() - start
    _write_snapshot(args.output, snapshot)
    return summary(snapshot)


def summary(snapshot: dict) -> dict:
    docs = snapshot["docs"]
    nll = [-row[str(token)] for doc in docs for token, row in zip(doc["ids"][1:], doc["scores"], strict=True)]
    mean_nll = fmean(nll)
    try:
        ppl = math.exp(mean_nll)
    except OverflowError:
        raise ValueError("Perplexity is not finite") from None
    _check(math.isfinite(ppl), "Perplexity is not finite")
    result: dict = dict(model=snapshot.get("model"), documents=len(docs), tokens=len(nll), mean_nll=mean_nll, ppl=ppl)
    if "gsm8k" in snapshot:
        scores = snapshot["gsm8k"]
        correct = scores.count("correct")
        result["gsm8k"] = {
            "n": len(scores),
            "correct": correct,
            "accuracy": correct / len(scores),
            "truncated": scores.count("truncated"),
            "invalid": scores.count("invalid"),
            "seconds": snapshot.get("gsm8k_seconds"),
        }
    return result


def partition_kl(p: dict, q: dict) -> float:
    """Lower bound on KL(P||Q) from shared tokens plus one tail bin (not full KL)."""
    shared = p.keys() & q.keys()
    p_tail = 1.0 - math.fsum(math.exp(p[key]) for key in shared)
    q_tail = 1.0 - math.fsum(math.exp(q[key]) for key in shared)
    if min(p_tail, q_tail) < -1e-4:
        raise ValueError("Reported token probabilities sum to more than one")
    p_tail, q_tail = max(0.0, p_tail), max(0.0, q_tail)
    explicit = math.fsum(math.exp(p[key]) * (p[key] - q[key]) for key in shared)
    tail = p_tail * math.log(p_tail / max(q_tail, TAIL_FLOOR)) if p_tail > 0 else 0.0
    result = explicit + tail
    _check(math.isfinite(result), "Partition KL is not finite")
    return max(0.0, result)


def _top1(row: dict[str, float]) -> int:
    """Break exact top-1 ties by the smallest token ID, independent of key order."""
    best = max(row.values())
    return min(int(key) for key, value in row.items() if value == best)


def compare(reference: dict, candidate: dict) -> dict:
    ref_top_k, ref_docs = _validated_docs(reference, "reference")
    cand_top_k, cand_docs = _validated_docs(candidate, "candidate")
    has_gsm8k = "gsm8k" in reference
    _check(
        ref_top_k == cand_top_k
        and has_gsm8k == ("gsm8k" in candidate)
        and (not has_gsm8k or reference["gsm8k_id"] == candidate["gsm8k_id"])
        and (not has_gsm8k or len(reference["gsm8k"]) == len(candidate["gsm8k"]))
        and len(ref_docs) == len(cand_docs),
        "Snapshots must use the same top-k, documents and GSM8K settings",
    )
    same, kls = 0, []
    for (ids, left_rows), (other_ids, right_rows) in zip(ref_docs, cand_docs, strict=True):
        _check(ids == other_ids, "Cannot compare different prompt token IDs")
        for p, q in zip(left_rows, right_rows, strict=True):
            same += _top1(p) == _top1(q)
            kls.append(partition_kl(p, q))
    baseline, current = summary(reference), summary(candidate)
    result = {"reference": baseline, "candidate": current, "top_k": ref_top_k}
    result["top1_agreement"] = same / len(kls)
    result["mean_partition_kl_lower_bound_nats"] = fmean(kls)
    result["relative_ppl_increase"] = current["ppl"] / baseline["ppl"] - 1
    if has_gsm8k:
        result["gsm8k_drop_pp"] = 100 * (baseline["gsm8k"]["accuracy"] - current["gsm8k"]["accuracy"])
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    collect = commands.add_parser("capture")
    collect.add_argument("output", type=Path)
    collect.add_argument("--base-url", default="http://127.0.0.1:8000")
    collect.add_argument("--api-key-file", type=Path, help="Read the bearer token from a private file")
    collect.add_argument("--model", default="nemochonk-nano")
    collect.add_argument("--text", required=True, type=Path, help="UTF-8, one short document per line")
    collect.add_argument("--top-k", type=int, default=20)
    collect.add_argument("--gsm8k", type=Path, help="Optional local GSM8K test JSONL")
    collect.add_argument("--limit", type=int, help="Use only the first N GSM8K examples")
    collect.add_argument("--workers", type=int, default=8)
    collect.add_argument("--max-tokens", type=int, default=1024)
    diff = commands.add_parser("compare")
    diff.add_argument("reference", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--max-ppl-increase", type=float, help="Fail above this relative PPL increase ratio (0.01 = 1%%)")
    diff.add_argument(
        "--max-gsm8k-drop-pp", type=float, help="Fail above this GSM8K accuracy drop in percentage points"
    )
    diff.add_argument("--min-top1", type=float, help="Fail below this top-1 agreement fraction")
    args = parser.parse_args(argv)
    failures: list[str] = []
    if args.action == "capture":
        if min(args.top_k, args.workers, args.max_tokens) < 1 or (args.limit is not None and args.limit < 1):
            parser.error("Counts must be positive")
        report = capture(args)
    else:
        thresholds = (args.max_ppl_increase, args.max_gsm8k_drop_pp, args.min_top1)
        if any(value is not None and not math.isfinite(value) for value in thresholds):
            parser.error("Thresholds must be finite")
        if args.min_top1 is not None and not 0.0 <= args.min_top1 <= 1.0:
            parser.error("--min-top1 must be between 0 and 1")
        report = compare(
            json.loads(args.reference.read_text(encoding="utf-8")),
            json.loads(args.candidate.read_text(encoding="utf-8")),
        )
        if args.max_ppl_increase is not None and report["relative_ppl_increase"] > args.max_ppl_increase:
            failures.append(
                f"relative PPL increase {report['relative_ppl_increase']:.6g} > {args.max_ppl_increase:.6g}"
            )
        if args.max_gsm8k_drop_pp is not None:
            if "gsm8k_drop_pp" not in report:
                parser.error("--max-gsm8k-drop-pp requires snapshots captured with --gsm8k")
            if report["gsm8k_drop_pp"] > args.max_gsm8k_drop_pp:
                failures.append(f"GSM8K drop {report['gsm8k_drop_pp']:.6g} pp > {args.max_gsm8k_drop_pp:.6g} pp")
        if args.min_top1 is not None and report["top1_agreement"] < args.min_top1:
            failures.append(f"top-1 agreement {report['top1_agreement']:.6g} < {args.min_top1:.6g}")
    print(json.dumps(report, indent=2, allow_nan=False))
    if failures:
        for failure in failures:
            print(f"Precision threshold failed: {failure}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
