# SPDX-License-Identifier: Apache-2.0
"""Measure an isolated, loopback-only Mistral 5 Nano server.

Run e.g. ``python benchmarks/benchmark_mistral5_serving.py --api-key-file
~/nano/api.key --concurrency 1 4 8 16 --rounds 6``. Each client starts a
new request as soon as the last finishes. Output is one JSON line per level,
without prompts, model output, token IDs, reasoning, or credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from collections import Counter
from pathlib import Path

import aiohttp
import regex as re

MODEL = "nemochonk-nano"
GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
COUNTERS = (
    "admission_rejections_total",
    "num_preemptions_total",
    "spec_decode_num_drafts_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
    "request_queue_time_seconds_count",
    "request_queue_time_seconds_sum",
)
FILLER = "The quick brown fox jumps over the lazy dog. "


def percentiles(values: list[float]) -> dict[str, float]:
    """Empirical nearest-rank percentiles; high percentiles can equal the max."""
    values = sorted(values)
    if not values:
        return {}
    return {f"p{p}": round(values[math.ceil(len(values) * p / 100) - 1], 3) for p in (50, 95, 99)}


def prompt(args, index: int) -> tuple[dict, str]:
    if args.workload == "chat" or (args.workload == "mixed" and index):
        a, b = 11 + index % 71, 7 + (index * 31) % 67
        question = f"只回答一个数字：{a} 加 {b} 等于几？" if index % 2 else f"{a} + {b}? Reply with the number only."
        return {
            "messages": [{"role": "user", "content": question}],
            "reasoning_effort": "low",
            "include_reasoning": True,
            "max_tokens": args.max_tokens,
        }, str(a + b)
    if args.workload in ("needle", "mixed"):
        code = str(73941 + index)
        before = {"start": 0, "middle": args.reps // 2, "end": args.reps}[args.position]
        text = (
            FILLER * before
            + f"The secret code is {code}. "
            + FILLER * (args.reps - before)
            + "\nQuestion: What is the secret code?\nAnswer:"
        )
        # return_token_ids would echo all 130K prompt IDs on the first SSE
        # event. Avoid an oversized event (and measuring JSON instead of TTFT).
        return {"prompt": text, "max_tokens": args.needle_tokens}, code
    return {
        "prompt": "The capital of France is",
        "max_tokens": args.max_tokens,
        "ignore_eos": True,
        "return_token_ids": True,
    }, "Paris"


async def read_stream(response, started: float, request: dict, expected: str) -> dict:
    """Count usage, not SSE events: one MTP event can contain several tokens."""
    first = visible = finish = usage = None
    done = False
    n_ids = 0
    answer = []
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        frame = json.loads(data)
        if "error" in frame:
            # Admission may fail after HTTP 200 commits headers but before the
            # first token. Never classify a partial generation as retryable.
            error = frame["error"]
            if first is None and isinstance(error, dict) and str(error.get("code")) == "503":
                return {"error": "stream_503"}
            return {"error": "stream_error"}
        usage = frame.get("usage") or usage
        for choice in frame.get("choices", []):
            delta = choice.get("delta", {})
            text = delta.get("content") or choice.get("text") or ""
            ids = choice.get("token_ids") or []
            n_ids += len(ids)
            elapsed = (time.perf_counter() - started) * 1000
            if first is None and (ids or text or delta.get("reasoning")):
                first = elapsed
            if text and visible is None:
                visible = elapsed
            answer.append(text)
            finish = choice.get("finish_reason") or finish
    end = (time.perf_counter() - started) * 1000
    if not done or not usage or first is None or visible is None or finish not in ("length", "stop"):
        return {"error": "incomplete_stream"}
    n = usage["completion_tokens"]
    text = "".join(answer).strip()
    if n < 1 or (request.get("return_token_ids") and n != n_ids):
        return {"error": "token_count"}
    if "messages" in request:
        correct = text == expected and finish == "stop"
    elif request.get("ignore_eos"):
        correct = n == request["max_tokens"] and text.startswith(expected)
    else:
        # An early needle can elicit a whole sentence before EOS. Accept
        # either form on line one, never a later guess or a partial number.
        match = re.fullmatch(r"(?:The secret code is )?([0-9]+)\.?", text.partition("\n")[0].strip(), re.I)
        correct = match is not None and match[1] == expected
    return {
        "correct": correct,
        "prompt": usage["prompt_tokens"],
        "output": n,
        "ttft_ms": first,
        "answer_ms": visible,
        "e2e_ms": end,
        "tpot_ms": (end - first) / (n - 1) if n > 1 else None,
    }


async def issue(client, request: dict, expected: str) -> dict:
    route = "/v1/chat/completions" if "messages" in request else "/v1/completions"
    payload = dict(request, model=MODEL, temperature=0, stream=True, stream_options={"include_usage": True})
    started = time.perf_counter()
    try:
        async with client.post(route, json=payload, allow_redirects=False) as response:
            if response.status != 200:
                return {"error": f"http_{response.status}"}
            return await read_stream(response, started, request, expected)
    except (
        aiohttp.ClientError,
        aiohttp.http_exceptions.HttpProcessingError,
        asyncio.TimeoutError,
        ValueError,
        KeyError,
        TypeError,
    ) as exc:
        return {"error": type(exc).__name__}


async def metrics(client) -> dict[str, float]:
    async with client.get("/metrics", timeout=aiohttp.ClientTimeout(total=10), allow_redirects=False) as response:
        response.raise_for_status()
        lines = (await response.text()).splitlines()
    values: dict[str, float] = {}
    for line in lines:
        if not line.startswith("vllm:") or f'model_name="{MODEL}"' not in line:
            continue
        name = line[5:].partition("{")[0]
        if name in GAUGES + COUNTERS:
            # Admission rejections have separate series for request and token limits.
            values[name] = values.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
    if not all(name in values for name in GAUGES):
        raise RuntimeError("Missing vLLM metrics for the target model")
    return values


async def monitor(client, stop: asyncio.Event, peak: dict) -> None:
    while not stop.is_set():
        sample = await metrics(client)
        for key in GAUGES:
            peak[key] = max(peak[key], sample[key])
        try:
            await asyncio.wait_for(stop.wait(), timeout=0.25)
        except asyncio.TimeoutError:
            continue


def summarize(rows: list[dict], elapsed: float) -> dict:
    ok = [row for row in rows if "error" not in row]
    failures = Counter(row["error"] for row in rows if "error" in row)
    report = {
        "requests": len(rows),
        "completed": len(ok),
        "incorrect": sum(not row["correct"] for row in ok),
        "errors": dict(failures),
        "seconds": round(elapsed, 3),
        "output_tok_s": round(sum(row["output"] for row in ok) / elapsed, 2),
        "output_tokens": sum(row["output"] for row in ok),
    }
    for key in ("ttft_ms", "answer_ms", "tpot_ms", "e2e_ms"):
        report[key] = percentiles([row[key] for row in ok if row[key] is not None])
    return report


async def benchmark(client, args, concurrency: int) -> dict:
    # Warm a short batch without adding its tokens, duration or latency samples.
    if not args.no_warmup:
        request = {"prompt": "The capital of France is", "max_tokens": 8, "return_token_ids": True, "ignore_eos": True}
        warm = await asyncio.gather(*(issue(client, request, "Paris") for _ in range(concurrency)))
        if not all(result.get("correct") for result in warm):
            raise RuntimeError("Warmup failed (for intentional overload, use --no-warmup)")
    before = await metrics(client)
    peak = dict.fromkeys(GAUGES, 0.0)
    stop = asyncio.Event()
    watcher = asyncio.create_task(monitor(client, stop, peak))

    async def worker(index: int) -> list[dict]:
        if args.duration is None:
            return [await issue(client, *prompt(args, index + turn * concurrency)) for turn in range(args.rounds)]
        rows = []
        # Use one shared deadline after warmup. Do not cancel in-flight requests
        # at the boundary: they must finish and count in the measured interval.
        while time.perf_counter() - start < args.duration:
            row = await issue(client, *prompt(args, index + len(rows) * concurrency))
            rows.append(row)
            if "error" in row or not row["correct"]:
                break
        return rows

    start = time.perf_counter()
    try:
        batches = await asyncio.gather(*(worker(i) for i in range(concurrency)))
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        await watcher
    after = await metrics(client)
    delta = {key: after[key] - before[key] for key in COUNTERS if key in before and key in after}
    rows = [item for batch in batches for item in batch]
    report = summarize(rows, elapsed)
    report.update(workload=args.workload, concurrency=concurrency, peak=peak, counters=delta)
    if args.duration is not None:
        report["requested_seconds"] = args.duration
    if args.workload in ("needle", "mixed"):
        report["position"] = args.position
        report["needle_tokens"] = args.needle_tokens
        report["retrieval"] = rows[:1] if args.workload == "mixed" else rows
        if args.workload == "mixed":
            report["short"] = summarize(rows[1:], elapsed)
    return report


def validated(report: dict, expect_rejections: bool) -> bool:
    errors = report["errors"]
    if "requested_seconds" in report and report["seconds"] < report["requested_seconds"]:
        return False
    if report["incorrect"] or not report["completed"] or report["counters"].get("num_preemptions_total"):
        return False
    if not expect_rejections:
        return not errors
    return (
        bool(errors)
        and set(errors) <= {"http_503", "stream_503"}
        and report["counters"].get("admission_rejections_total") == sum(errors.values())
    )


async def main(args) -> bool:
    if not 1 <= args.port <= 65535 or min(args.rounds, args.reps, *args.concurrency) < 1:
        raise ValueError("Expected positive counts and a valid port")
    if max(args.concurrency) > 128 or not 1 <= args.max_tokens <= 8192 or args.reps > 13103:
        raise ValueError("Stay within 128 clients, 8192 output tokens and 13103 filler repetitions")
    if args.workload == "mixed" and args.rounds != 1:
        raise ValueError("Use --rounds 1 for one needle interleaved with short questions")
    if args.duration is not None and (
        not 1 <= args.duration <= 86400 or args.workload not in ("chat", "fixed") or args.expect_rejections
    ):
        raise ValueError("Use --duration 1..86400 with chat or fixed, without intentional overload")
    token = args.api_key_file.read_text().strip()
    if not token:
        raise ValueError("Expected a nonempty API key")
    success = True
    async with aiohttp.ClientSession(
        base_url=f"http://127.0.0.1:{args.port}",
        headers={"Authorization": f"Bearer {token}"},
        connector=aiohttp.TCPConnector(limit=max(args.concurrency) + 4),
        timeout=aiohttp.ClientTimeout(total=300),
        trust_env=False,
    ) as client:
        async with client.get("/v1/models", allow_redirects=False) as response:
            response.raise_for_status()
            model = (await response.json())["data"][0]
        if (model["id"], model["max_model_len"]) != (MODEL, 131072):
            raise RuntimeError("Expected the Nano 128K endpoint")
        for concurrency in args.concurrency:
            report = await benchmark(client, args, concurrency)
            report["model"] = Path(model["root"]).name
            print(json.dumps(report, allow_nan=False), flush=True)
            if not validated(report, args.expect_rejections):
                success = False
    return success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workload", choices=("fixed", "chat", "needle", "mixed"), default="fixed")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1])
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--rounds", type=int, default=1, help="Measured requests per client")
    length.add_argument("--duration", type=int, help="Minimum seconds of closed-loop chat or fixed load per level")
    parser.add_argument("--max-tokens", type=int, default=128, help="Fixed length, or chat budget including reasoning")
    parser.add_argument("--reps", type=int, default=13000, help="Filler repetitions for needle and mixed")
    parser.add_argument("--needle-tokens", type=int, choices=(4, 16), default=16, help="Needle reply budget")
    parser.add_argument("--position", choices=("start", "middle", "end"), default="middle")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument(
        "--expect-rejections",
        action="store_true",
        help="Require both successes and verified HTTP or pre-token SSE 503s",
    )
    raise SystemExit(0 if asyncio.run(main(parser.parse_args())) else 1)
