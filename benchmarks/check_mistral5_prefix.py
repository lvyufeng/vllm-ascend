# SPDX-License-Identifier: Apache-2.0
"""Compare a real prefix hit with a repeat miss on an isolated Nano server.

Run once without caching (--uncached) and once with --prefix-caching on
the server. A new cache salt forces a miss without changing the model input.
Report aggregate evidence only, never prompt IDs, answers or bearer tokens.
"""

from __future__ import annotations

import argparse
import json
import secrets
import time
from pathlib import Path
from statistics import fmean

import regex as re
import requests
from check_mistral5_api import COMPLETE, MODEL, MODELS, Probe, metric, read_key, require, usage_counts
from eval_mistral5_w8a8 import partition_kl

_FILLER = "The quick brown fox jumps over the lazy dog. "
_CODE = re.compile(r"(?:The secret code is )?([0-9]+)\.?", re.I)


def cases(long: bool):
    # The unconstrained completion may continue after the requested answer.
    yield (
        "reference",
        " ".join(f"tokalphax{i % 997}" for i in range(1599))
        + ("\n\nQuestion: reply with the single word ALPHA-ONE.\nAnswer:"),
        "ALPHA-ONE",
    )
    # Use the same ten-token filler as the serving benchmark. Check actual
    # usage and prefix counters rather than guessing from the number of words.
    for reps in (100, 407, 799, 1636, *((3275, 6551, 10400, 13000) if long else ())):
        code = str(73941 + reps)
        prompt = (
            _FILLER * (reps // 2)
            + f"The secret code is {code}. "
            + _FILLER * (reps - reps // 2)
            + "\nQuestion: What is the secret code?\nAnswer:"
        )
        yield f"needle-{reps}", prompt, code


def counters(probe: Probe) -> tuple[float, float]:
    with probe.request("/metrics") as response:
        lines = response.text.splitlines()
    label = f'model_name="{MODEL}"'
    return metric(lines, "prefix_cache_queries_total", label), metric(lines, "prefix_cache_hits_total", label)


def generate(probe: Probe, prompt: str, salt: str, expected: str, *, expect_hit: bool, uncached: bool) -> dict:
    payload = dict(
        model=MODEL,
        prompt=prompt,
        temperature=0,
        max_tokens=48 if expected.startswith("ALPHA-") else 16,
        return_token_ids=True,
        return_tokens_as_token_ids=True,
        logprobs=20,
        cache_salt=salt,
    )
    before = counters(probe)
    start = time.monotonic()
    with probe.request(COMPLETE, payload) as response:
        data = response.json()
    elapsed = time.monotonic() - start
    after = counters(probe)
    queries, hits = (int(x - y) for x, y in zip(after, before, strict=True))
    usage = usage_counts(data["usage"])
    n = usage["prompt_tokens"]
    require(queries == n or (uncached and queries == 0), "unexpected query count; use an isolated replica")
    if expect_hit and not uncached:
        require(0 < hits < n and hits % 128 == 0, "missing or misaligned hybrid hit")
    else:
        require(hits == 0, "unexpected cache hit on control request")
    choice = data["choices"][0]
    ids = choice["token_ids"]
    rows = choice["logprobs"]["top_logprobs"]
    require(choice["finish_reason"] in ("stop", "length"), "incomplete response")
    require(len(choice["prompt_token_ids"]) == n, "missing prompt IDs")
    require(len(ids) == len(rows) == usage["completion_tokens"], "misaligned completion scores")
    require(all(f"token_id:{t}" in row for t, row in zip(ids, rows, strict=True)), "missing selected token")
    first = choice["text"].strip().partition("\n")[0].strip()
    match = _CODE.fullmatch(first)
    correct = first == expected if expected.startswith("ALPHA-") else bool(match and match[1] == expected)
    return dict(
        prompt=choice["prompt_token_ids"],
        ids=ids,
        scores=rows,
        hits=hits,
        correct=correct,
        answer_check="pass" if correct else "wrong_value" if match else "unexpected_format",
        finish=choice["finish_reason"],
        seconds=round(elapsed, 4),
    )


def compare(a: dict, b: dict) -> dict:
    """Include the first differing decision but never compare different histories."""
    require(a["prompt"] == b["prompt"], "different prompt token IDs")
    kls = []
    divergence = None
    for i, (left, right) in enumerate(zip(a["ids"], b["ids"], strict=False)):
        p, q = a["scores"][i], b["scores"][i]
        kls.append(partition_kl(p, q))
        if left != right:
            divergence = i
            break
    if divergence is None and len(a["ids"]) != len(b["ids"]):
        divergence = len(kls)
    return dict(
        first_difference=divergence,
        same_finish=a["finish"] == b["finish"],
        positions=len(kls),
        mean_partition_kl=fmean(kls),
        first_partition_kl=kls[0],
    )


def trial(probe: Probe, prompt: str, expected: str, uncached: bool) -> dict:
    salt = secrets.token_hex(16)
    cold, hit, repeat, fresh = [
        generate(probe, prompt, key, expected, expect_hit=warm, uncached=uncached)
        for key, warm in ((salt, False), (salt, True), (salt, True), (secrets.token_hex(16), False))
    ]
    rows = (cold, hit, repeat, fresh)
    result = dict(
        prompt_tokens=len(cold["prompt"]),
        hit_tokens=[r["hits"] for r in rows],
        seconds=[r["seconds"] for r in rows],
        correct=[r["correct"] for r in rows],
        answer_checks=[r["answer_check"] for r in rows],
        cold_vs_repeat=compare(cold, fresh),
        cold_vs_hit=compare(cold, hit),
        hit_vs_hit=compare(hit, repeat),
    )
    if expected == "ALPHA-ONE":
        # A new suffix must neither reuse the old answer nor claim hits past
        # the end of the shared token history.
        suffix = generate(
            probe, prompt.replace(expected, "ALPHA-TWO"), salt, "ALPHA-TWO", expect_hit=True, uncached=uncached
        )
        common = next(
            (i for i, pair in enumerate(zip(cold["prompt"], suffix["prompt"], strict=False)) if pair[0] != pair[1]),
            None,
        )
        require(common is not None and suffix["hits"] <= common, "invalid changed-suffix hit")
        result["suffix"] = dict(hit_tokens=suffix["hits"], shared_tokens=common, correct=suffix["correct"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--uncached", action="store_true", help="Expect no hits on the baseline replica")
    parser.add_argument("--long", action="store_true", help="Also run 32K through 130K retrieval")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--strict", action="store_true", help="Fail on any token or finish-reason difference")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    ok = True
    with requests.Session() as session:
        session.trust_env = False
        probe = Probe(session, 8000)
        probe.status(MODELS, 401)
        session.headers["Authorization"] = "Bearer " + read_key(args.api_key_file)
        probe.model()
        probe.idle()
        for case, prompt, expected in cases(args.long):
            for index in range(args.rounds):
                result = trial(probe, prompt, expected, args.uncached)
                print(
                    json.dumps(dict(case=case, round=index, uncached=args.uncached, **result), allow_nan=False),
                    flush=True,
                )
                ok &= all(result["correct"])
                if "suffix" in result:
                    ok &= result["suffix"]["correct"]
                if args.strict:
                    for pair in ("cold_vs_repeat", "cold_vs_hit", "hit_vs_hit"):
                        ok &= result[pair]["first_difference"] is None and result[pair]["same_finish"]
        probe.idle()
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
