# SPDX-License-Identifier: Apache-2.0
"""Manage one loopback-only Nano server in a private Linux directory.

Activate the vLLM/CANN environment first. Example:
    python examples/serve_mistral5.py --state-dir ~/nano start /models/nano
    python examples/serve_mistral5.py --state-dir ~/nano wait
    python examples/serve_mistral5.py --state-dir ~/nano metrics
    python examples/serve_mistral5.py --state-dir ~/nano stop --if-idle

Only the two generation endpoints, model listing and local probes are enabled.
The API key protects /v1, not the probes. Never expose this port directly.
For supervised deployments use the same vLLM arguments with a process manager.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import secrets
import shutil
import socket
import stat
import subprocess
import tempfile
import time
from pathlib import Path

import psutil
import requests
from prometheus_client.parser import text_string_to_metric_families

HOST = "127.0.0.1"
MODEL = "nemochonk-nano"
CONTEXT = 131072
DRAIN_SECONDS = 90
IDLE_GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")


def serve_args(args) -> list[str]:
    if not 1 <= args.port <= 65535:
        raise ValueError("Expected a nonzero TCP port in the range 1..65535")
    prefix_caching = getattr(args, "prefix_caching", False)
    if prefix_caching and (getattr(args, "vision", False) or getattr(args, "kv_int8", False)):
        raise ValueError("Nano prefix caching requires text-only mode with BF16 KV")
    model = args.model.resolve(strict=True)
    for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
        if not (model / name).is_file():
            raise ValueError(f"Missing {name} in {model}")
    desc = model / "quant_model_description.json"
    quant = []
    if desc.is_file():
        if json.loads(desc.read_text()).get("model_quant_type") != "W8A8_DYNAMIC":
            raise ValueError("Expected a W8A8_DYNAMIC checkpoint")
        quant = ["--quantization", "ascend"]
    speculative = ["--speculative-config", '{"method":"mtp","num_speculative_tokens":3}'] if args.mtp else []
    kv_int8 = ["--kv-cache-dtype", "int8"] if getattr(args, "kv_int8", False) else []
    max_tokens = args.seqs * (4 if args.mtp else 1)
    graph = {
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "cudagraph_capture_sizes": [1 << i for i in range(max_tokens.bit_length())],
    }
    executable = shutil.which("vllm")
    if not executable:
        raise ValueError("Activate the environment containing vllm first")
    # fmt: off
    return [
        executable, "serve", str(model), "--served-model-name", MODEL,
        "--host", HOST, "--port", str(args.port),
        "--middleware",
        "vllm_ascend.models.mistral5.serving.NanoVisionRoutes"
        if getattr(args, "vision", False)
        else "vllm_ascend.models.mistral5.serving.NanoTextRoutes",
        "--tokenizer-mode", "mistral", "--config-format", "mistral", "--load-format", "mistral",
        "--reasoning-parser", "mistral", "--tool-call-parser", "mistral", "--enable-auto-tool-choice",
        *([] if getattr(args, "vision", False) else ["--language-model-only"]),
        "--dtype", "bfloat16", *quant, *kv_int8,
        "--tensor-parallel-size", "8", "--max-model-len", str(CONTEXT),
        "--max-num-seqs", str(args.seqs), "--max-num-batched-tokens", str(args.batch_tokens),
        "--long-prefill-token-threshold", str(args.long_prefill_tokens),
        "--prefill-schedule-interval", str(args.prefill_interval),
        "--max-num-queued-reqs", str(args.seqs * 2), "--max-num-queued-tokens", str(CONTEXT + 16384),
        "--override-generation-config", '{"max_new_tokens":8192}',
        "--enable-prefix-caching" if prefix_caching else "--no-enable-prefix-caching",
        "--gpu-memory-utilization", "0.65",
        "--num-gpu-blocks-override", str(args.blocks), *speculative,
        "--compilation-config", json.dumps(graph, separators=(",", ":")),
        "--shutdown-timeout", str(DRAIN_SECONDS), "--enable-request-id-headers",
        "--disable-log-requests", "--disable-log-outputs", "--disable-fastapi-docs",
        "--disable-access-log-for-endpoints", "/health,/metrics",
    ]
    # fmt: on


def owned_process(record: dict) -> psutil.Process | None:
    """Never signal a process using a PID alone, even after a crash or reboot."""
    try:
        proc = psutil.Process(record["pid"])
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        cmd, expected = proc.cmdline(), record["argv"]
        if (
            proc.create_time() != record["created"]
            or proc.uids().real != os.getuid()
            or os.getsid(proc.pid) != proc.pid
            or cmd[-len(expected) :] != expected
            or expected[1] != "serve"
            or Path(expected[0]).name != "vllm"
        ):
            raise RuntimeError("Server identity mismatch; refusing to manage this PID")
        return proc
    except (psutil.NoSuchProcess, ProcessLookupError):
        return None


def read_key(key: Path) -> str:
    info = key.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("Expected an owner-only regular API key file (mode 0600)")
    token = key.read_text().strip()
    if not token or not token.isascii() or not token.isprintable() or " " in token or token.startswith("-"):
        raise ValueError("Invalid bearer token in API key file")
    return token


def private_config(key: Path) -> Path:
    """Supply the key through vLLM's YAML parser, never argv or a logged worker environment."""
    if not key.exists() and not key.is_symlink():
        with key.open("x") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(secrets.token_hex(32) + "\n")
    token = read_key(key)
    config = key.with_name("auth.yaml")
    if config.is_symlink():
        raise ValueError("Refusing a symlink for the private configuration")
    # JSON is valid YAML; quote the key even if it looks like a YAML scalar.
    with tempfile.NamedTemporaryFile("w", dir=key.parent, delete=False) as config_file:
        json.dump({"api-key": [token]}, config_file)
    Path(config_file.name).replace(config)
    return config


def start(args, state: Path, key: Path) -> dict:
    command = serve_args(args)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, args.port))
    command.extend(["--config", str(private_config(key))])
    # The Python frontend redacts api_key in its startup summary. A secondary
    # Rust frontend would receive the parsed arguments on its command line.
    env = dict(os.environ, VLLM_USE_RUST_FRONTEND="0", VLLM_MAX_N_SEQUENCES="1", VLLM_MAX_COMPLETION_PROMPTS="1")
    # On the validated TP8 stack the short, aligned suffix prefill showed
    # divergent greedy replays under AIV, even on repeat misses. Use the tested
    # default collective selection for this experimental profile only.
    if "--enable-prefix-caching" in command:
        env.pop("HCCL_OP_EXPANSION_MODE", None)
    for name in (
        "VLLM_API_KEY",
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE",
        "VLLM_SERVER_DEV_MODE",
        "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
    ):
        env.pop(name, None)
    log_path = state.parent / f"serve-{time.time_ns()}.log"
    with log_path.open("xb") as log:
        child = subprocess.Popen(
            command,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        record = {
            "pid": child.pid,
            "created": psutil.Process(child.pid).create_time(),
            "argv": command,
            "port": args.port,
            "log": str(log_path),
        }
        temp = state.with_suffix(".new")
        temp.write_text(json.dumps(record, indent=2))
        temp.replace(state)
    except BaseException:
        child.terminate()
        raise
    print(f"Started PID {child.pid}, not yet ready. Log: {log_path}", flush=True)
    return record


def expect_ok(response: requests.Response) -> None:
    if response.status_code != 200:
        raise requests.HTTPError(f"Unexpected HTTP {response.status_code} at {response.url}", response=response)


def parse_metrics(text: str) -> dict[str, float]:
    """Select one TP replica. Do not export arbitrary labels, paths or config fields."""
    names = IDLE_GAUGES + (
        "prefix_cache_queries_total",
        "prefix_cache_hits_total",
        "mm_cache_queries_total",
        "mm_cache_hits_total",
        "num_preemptions_total",
        "prompt_tokens_total",
        "generation_tokens_total",
        "spec_decode_num_draft_tokens_total",
        "spec_decode_num_accepted_tokens_total",
    )
    values: dict[str, float] = {}
    for family in text_string_to_metric_families(text):
        for sample in family.samples:
            if not sample.name.startswith("vllm:") or sample.labels.get("model_name") != MODEL:
                continue
            name = sample.name.removeprefix("vllm:")
            if name == "request_success_total" and sample.labels.get("finished_reason") in (
                "stop",
                "length",
                "abort",
                "error",
                "repetition",
            ):
                name = f"finished_{sample.labels['finished_reason']}_total"
            elif name == "admission_rejections_total" and sample.labels.get("reason") in (
                "max_num_queued_reqs",
                "max_num_queued_tokens",
            ):
                name = f"rejected_{sample.labels['reason']}_total"
            elif name not in names:
                continue
            if name in values or not math.isfinite(sample.value) or sample.value < 0:
                raise ValueError(f"Invalid or ambiguous Nano metric: {name}")
            values[name] = sample.value
    if not all(key in values for key in IDLE_GAUGES):
        raise ValueError("Missing Nano running, waiting or KV gauge")
    return values


def snapshot(record: dict) -> dict:
    with requests.Session() as client:
        client.trust_env = False
        response = client.get(f"http://{HOST}:{record['port']}/metrics", timeout=10, allow_redirects=False)
        expect_ok(response)
        stats = parse_metrics(response.text)
    return dict(pid=record["pid"], idle=all(stats[name] == 0 for name in IDLE_GAUGES), **stats)


def check(record: dict, key: Path, generate: bool) -> None:
    base = f"http://{HOST}:{record['port']}"
    with requests.Session() as client:
        client.trust_env = False
        expect_ok(client.get(f"{base}/health", timeout=10, allow_redirects=False))
        models = f"{base}/v1/models"
        if client.get(models, timeout=10, allow_redirects=False).status_code != 401:
            raise RuntimeError("The API did not reject an unauthenticated request")
        if "--middleware" in record["argv"]:
            blocked = client.post(f"{base}/invocations", json={}, timeout=10, allow_redirects=False)
            if blocked.status_code != 404:
                raise RuntimeError("Unexpected inference route; do not send traffic")
        client.headers["Authorization"] = f"Bearer {read_key(key)}"
        response = client.get(models, timeout=10, allow_redirects=False)
        expect_ok(response)
        model = response.json()["data"][0]
        if (model["id"], model["root"], model["max_model_len"]) != (MODEL, record["argv"][2], CONTEXT):
            raise RuntimeError("Unexpected served model or context length")
        if generate:
            response = client.post(
                f"{base}/v1/chat/completions",
                json={
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "请只回答一个数字：23加19等于几？"}],
                    "reasoning_effort": "low",
                    "include_reasoning": False,
                    "temperature": 0,
                    "max_tokens": 256,
                },
                timeout=90,
                allow_redirects=False,
            )
            expect_ok(response)
            choice = response.json()["choices"][0]
            message = choice["message"]
            if (
                choice["finish_reason"] != "stop"
                or (message["content"] or "").strip() != "42"
                or message.get("reasoning")
            ):
                raise RuntimeError("Chat canary failed; do not send traffic")
    print(f"{'Ready' if generate else 'Healthy'}: {model['root']} at {base}/v1, PID {record['pid']}")


def stop(proc: psutil.Process) -> None:
    # Signal only the parent: vLLM must be able to drain its workers. Check
    # the original descendants even if their parent exits before they do.
    workers = []
    for child in proc.children(recursive=True):
        try:
            if child.name().startswith("VLLM::"):
                workers.append(child)
        except psutil.NoSuchProcess:
            continue
    proc.terminate()
    _, remaining = psutil.wait_procs([proc, *workers], timeout=DRAIN_SECONDS + 60)
    live = []
    for child in remaining:
        try:
            if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                live.append(child.pid)
        except psutil.NoSuchProcess:
            continue
    if live:
        raise TimeoutError(f"Shutdown incomplete; inspect PIDs {live} before restarting")
    print(f"Stopped PID {proc.pid}; checked {len(workers)} engine/worker processes")


def add_serve_options(launch: argparse.ArgumentParser) -> None:
    """Keep foreground, detached and unsupervised launches on the same contract."""
    launch.add_argument("model", type=Path)
    launch.add_argument("--port", type=int, default=8000)
    launch.add_argument("--seqs", type=int, choices=(16, 32, 64), default=16)
    launch.add_argument("--blocks", type=int, choices=(2048, 4096), default=2048)
    launch.add_argument("--batch-tokens", type=int, choices=(2048, 4096, 8192), default=8192)
    launch.add_argument(
        "--long-prefill-tokens",
        type=int,
        choices=(0, 512, 1024, 2048),
        default=512,
        help="Per-request prefill chunk cap when other requests are present (0 disables it)",
    )
    launch.add_argument(
        "--prefill-interval",
        type=int,
        choices=(1, 4, 8, 16),
        default=1,
        help="Admit prefills every N engine steps while decoding (1 allows interleaving on every step)",
    )
    launch.add_argument("--mtp", action=argparse.BooleanOptionalAction, default=True)
    launch.add_argument(
        "--prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse aligned GDP state and DSA KV/indexer blocks (experimental; text with BF16 KV only)",
    )
    launch.add_argument(
        "--kv-int8",
        action="store_true",
        help="Store sparse MQA main KV as int8 C8 rows; indexer key and MTP draft stay BF16",
    )
    launch.add_argument(
        "--vision",
        action="store_true",
        help="Enable the Pixtral image tower (default: text-only launch)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    add_serve_options(actions.add_parser("start"))
    for name in ("status", "check"):
        actions.add_parser(name)
    for name in ("metrics", "stop"):
        action = actions.add_parser(name)
        action.add_argument("--expect-pid", type=int, help="Refuse to act on a replacement server")
        action.add_argument(
            "--if-idle",
            action="store_true",
            help="Require zero running, waiting and KV usage; block new admissions first",
        )
    actions.add_parser("wait").add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.state_dir.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        parser.error("Use a dedicated, owner-only state directory (mode 0700)")
    state, key = root / "server.json", root / "api.key"
    with (root / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = json.loads(state.read_text()) if state.is_file() else {}
        proc = owned_process(record) if record else None
        if args.action == "start":
            if proc:
                parser.error(f"Already running: PID {proc.pid}")
            start(args, state, key)
            return
        if not proc:
            parser.error("Not running")
        if args.action in ("metrics", "stop"):
            if args.expect_pid is not None and proc.pid != args.expect_pid:
                parser.error("Different server PID; check status before proceeding")
            if args.action == "metrics" or args.if_idle:
                stats = snapshot(record)
                if args.action == "metrics":
                    print(json.dumps(stats, allow_nan=False))
                if args.if_idle and not stats["idle"]:
                    parser.error("Server is busy; stop new admissions and wait for it to drain")
                if args.action == "metrics":
                    return
        if args.action == "stop":
            stop(proc)
            return
    if args.action == "wait":
        deadline = time.monotonic() + args.timeout
        while True:
            if not owned_process(record):
                raise RuntimeError(f"Exited before startup; inspect {record['log']}")
            try:
                check(record, key, generate=True)
                return
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as error:
                if isinstance(error, requests.HTTPError) and error.response.status_code != 503:
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Not ready; inspect {record['log']}") from error
                try:
                    proc.wait(timeout=min(5, remaining))
                except psutil.TimeoutExpired:
                    continue
    check(record, key, generate=args.action == "check")


if __name__ == "__main__":
    main()
