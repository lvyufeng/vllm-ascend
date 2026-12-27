# SPDX-License-Identifier: Apache-2.0
"""Exercise a running, isolated Nano launcher on loopback; emit no request or response bodies.

Use ``--cancel`` only on an idle test replica. It introduces one intentional
client disconnect and checks slot and KV release before a fresh generation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import time
from pathlib import Path

import requests

MODEL = "nemochonk-nano"
CONTEXT = 131072
CHAT = "/v1/chat/completions"
COMPLETE = "/v1/completions"
MODELS = "/v1/models"
WEATHER = {
    "type": "function",
    "function": {
        "name": "lookup_weather",
        "description": "Look up the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": False,
        },
    },
}
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "integer"}, "city": {"type": "string"}},
    "required": ["answer", "city"],
    "additionalProperties": False,
}


class CheckError(Exception):
    """Only use fixed, content-free messages in client reports."""


def require(ok: bool, label: str) -> None:
    if not ok:
        raise CheckError(label)


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def usage_counts(usage: dict) -> dict:
    counts = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    require(all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in counts.values()), "invalid usage")
    require(counts["prompt_tokens"] + counts["completion_tokens"] == counts["total_tokens"], "inconsistent usage")
    return counts


def metric(lines: list[str], name: str, label: str = "") -> float:
    values = [float(line.split()[-1]) for line in lines if line.startswith("vllm:" + name + "{") and label in line]
    require(bool(values) and all(math.isfinite(v) for v in values), "missing metrics")
    return sum(values)


def frames(response: requests.Response):
    require(response.headers.get("Content-Type", "").startswith("text/event-stream"), "expected SSE")
    for raw in response.iter_lines():
        if raw.startswith(b"data:"):
            data = raw[5:].strip()
            if data == b"[DONE]":
                return
            event = json.loads(data)
            require(isinstance(event, dict) and "error" not in event, "SSE error")
            yield event
    raise CheckError("missing [DONE]")


class Probe:
    def __init__(self, session: requests.Session, port: int):
        self.session = session
        self.base = f"http://127.0.0.1:{port}"
        self.checks: dict[str, dict] = {}

    def run(self, name, check, *args, **kwargs) -> None:
        start = time.perf_counter()
        try:
            details = check(*args, **kwargs)
            item = {"ok": True, **details}
        except CheckError as exc:
            item = {"ok": False, "error": str(exc)}
        except (OSError, requests.RequestException, AttributeError, IndexError, KeyError, ValueError, TypeError) as exc:
            item = {"ok": False, "error": type(exc).__name__}
        item["seconds"] = round(time.perf_counter() - start, 3)
        self.checks[name] = item

    def request(self, path, payload=None, *, expected=200, stream=False, headers=None) -> requests.Response:
        response = self.session.request(
            "GET" if payload is None else "POST",
            self.base + path,
            json=payload,
            headers=headers,
            timeout=(5, 90),
            allow_redirects=False,
            stream=stream,
        )
        if response.status_code != expected:
            response.close()
            raise CheckError(f"expected HTTP {expected}, got {response.status_code}")
        if expected == 200 and path in (CHAT, COMPLETE) and not response.headers.get("x-request-id"):
            response.close()
            raise CheckError("missing x-request-id")
        return response

    def status(self, path, expected, payload=None, headers=None) -> dict:
        with self.request(path, payload, expected=expected, headers=headers) as response:
            return {"http": response.status_code}

    def model(self) -> dict:
        with self.request(MODELS) as response:
            models = response.json()["data"]
        require(len(models) == 1 and models[0]["id"] == MODEL, "unexpected model")
        require(models[0]["max_model_len"] == CONTEXT, "unexpected context limit")
        return {"http": 200, "context": CONTEXT}

    def chat(self, messages, *, finish="stop", **options) -> tuple[dict, dict]:
        payload = dict(model=MODEL, temperature=0, reasoning_effort="low", include_reasoning=False, max_tokens=512)
        with self.request(CHAT, dict(payload, messages=messages, **options)) as response:
            body = response.json()
        choice = body["choices"][0]
        require(choice["finish_reason"] == finish, "unexpected finish reason")
        message = choice["message"]
        require(not message.get("reasoning") and not message.get("reasoning_content"), "unexpected reasoning")
        require("[THINK]" not in (message.get("content") or ""), "reasoning in content")
        return message, usage_counts(body["usage"])

    def streaming(self, include: bool) -> dict:
        payload = dict(
            model=MODEL,
            temperature=0,
            messages=[user("请只回答一个数字：23加19等于几？")],
            max_tokens=256,
            stream=True,
            stream_options={"include_usage": True},
            reasoning_effort="low",
            include_reasoning=include,
        )
        started = time.perf_counter()
        content: list[str] = []
        finish, usage, reason_chars = None, None, 0
        first = visible = None
        with self.request(CHAT, payload, stream=True) as response:
            for event in frames(response):
                usage = event.get("usage") or usage
                for choice in event.get("choices", []):
                    delta = choice.get("delta") or {}
                    text = delta.get("content") or ""
                    content.append(text)
                    reason_chars += len(delta.get("reasoning") or delta.get("reasoning_content") or "")
                    if first is None and (text or reason_chars):
                        first = time.perf_counter() - started
                    if visible is None and text:
                        visible = time.perf_counter() - started
                    finish = choice.get("finish_reason") or finish
        require(finish == "stop" and "".join(content).strip() == "42", "incorrect or truncated stream")
        require(bool(reason_chars) == include, "reasoning toggle failed")
        if usage is None or first is None or visible is None:
            raise CheckError("missing stream usage or timestamps")
        return dict(
            usage_counts(usage),
            reasoning_chars=reason_chars,
            first_ms=round(1000 * first),
            answer_ms=round(1000 * visible),
        )

    def history(self) -> dict:
        message, usage = self.chat(
            [
                {"role": "system", "content": "Follow instructions concisely."},
                user("The secret word is bluebird."),
                {"role": "assistant", "content": "Understood."},
                user("What is the secret word? Reply with the word only."),
            ]
        )
        require(message["content"].strip().lower() == "bluebird", "incorrect history recall")
        return usage

    def structured(self) -> dict:
        message, usage = self.chat(
            [user("Return a JSON object with integer field answer for 2 + 2 and string field city set to Paris.")],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "result", "strict": True, "schema": SCHEMA},
            },
        )
        value = json.loads(message["content"])
        require(value == {"answer": 4, "city": "Paris"} and isinstance(value["answer"], int), "wrong structured answer")
        return usage

    def tools(self) -> dict:
        messages = [
            user("Use lookup_weather for Paris. Return only the integer temperature in Celsius, without units.")
        ]
        message, usage = self.chat(messages, tools=[WEATHER], tool_choice="auto", finish="tool_calls")
        calls = message["tool_calls"]
        require(len(calls) == 1 and calls[0]["type"] == "function" and bool(calls[0]["id"]), "invalid tool call")
        call = calls[0]
        function = call["function"]
        require(
            function["name"] == "lookup_weather" and json.loads(function["arguments"]) == {"city": "Paris"},
            "wrong tool arguments",
        )
        # Never execute a generated tool call. Feed back a synthetic observation under its original ID.
        messages += [
            {"role": "assistant", "content": None, "tool_calls": calls},
            {"role": "tool", "tool_call_id": call["id"], "content": '{"city":"Paris","temperature_c":21}'},
        ]
        reply, final = self.chat(messages, tools=[WEATHER], tool_choice="none")
        require(reply["content"].strip() == "21" and not reply.get("tool_calls"), "tool result not reflected")
        return {"calls": 1, "completion_tokens": usage["completion_tokens"] + final["completion_tokens"]}

    def snapshot(self) -> dict[str, float]:
        with self.request("/metrics") as response:
            lines = [line for line in response.text.splitlines() if f'model_name="{MODEL}"' in line]
        return {
            "running": metric(lines, "num_requests_running"),
            "waiting": metric(lines, "num_requests_waiting"),
            "kv": metric(lines, "kv_cache_usage_perc"),
            "generated": metric(lines, "generation_tokens_total"),
            "finished": metric(lines, "request_success_total"),
            "aborts": metric(lines, "request_success_total", 'finished_reason="abort"'),
        }

    def idle(self) -> dict[str, float]:
        deadline = time.monotonic() + 10
        while True:
            stats = self.snapshot()
            if stats["running"] == stats["waiting"] == stats["kv"] == 0:
                return stats
            if time.monotonic() >= deadline:
                raise CheckError("running slots, waiting requests or KV still in use")
            time.sleep(0.1)

    def cancel(self) -> dict:
        before = self.idle()
        budget = 4096
        payload = dict(
            model=MODEL,
            prompt="The capital of France is",
            temperature=0,
            stream=True,
            ignore_eos=True,
            max_tokens=budget,
        )
        with self.request(COMPLETE, payload, stream=True) as response:
            for i, event in enumerate(frames(response)):
                if i >= 3 and any(choice.get("text") for choice in event["choices"]):
                    active = self.snapshot()
                    require(active["running"] == 1 and active["kv"] > 0, "expected one active decode")
                    require(active["generated"] > before["generated"], "generation did not start")
                    break
            else:
                raise CheckError("no stream to disconnect")
        closed = time.monotonic()
        after = self.idle()
        released_ms = round((time.monotonic() - closed) * 1000)
        # AsyncLLM.abort can pop the request before finished-request statistics
        # are emitted. Validate actual slot/KV release and early termination.
        aborts = after["aborts"] - before["aborts"]
        generated = after["generated"] - before["generated"]
        require(aborts in (0, 1) and after["finished"] - before["finished"] == aborts, "unexpected finish")
        require(0 < generated < budget / 4, "decode did not stop early")
        message, usage = self.chat([user("23 + 19? Reply with only the number.")])
        require(message["content"].strip() == "42", "generation after disconnect failed")
        recovered = self.idle()
        require(recovered["generated"] - after["generated"] == usage["completion_tokens"], "unaccounted generation")
        return {"abort_delta": aborts, "generated": generated, "released_ms": released_ms, "recovered": True}

    def exercise(self, token: str, *, cancel: bool, guards: bool) -> None:
        self.run("anonymous", self.status, MODELS, 401)
        self.run("wrong_key", self.status, MODELS, 401, headers={"Authorization": "Bearer intentionally-invalid"})
        if not all(result["ok"] for result in self.checks.values()):
            return
        self.session.headers["Authorization"] = f"Bearer {token}"
        self.run("model", self.model)
        if not self.checks["model"]["ok"]:
            return
        example = dict(model=MODEL, prompt="Hello", max_tokens=1)
        self.run("unknown_model", self.status, COMPLETE, 404, dict(example, model="not-this-model"))
        self.run("invalid_parameter", self.status, COMPLETE, 400, dict(example, temperature=-1))
        # 1065 is an ordinary Tekken token, not a control token.
        self.run("context_limit", self.status, COMPLETE, 400, dict(example, prompt=[1065] * (CONTEXT + 1)))
        if guards:
            self.run("alternate_route", self.status, "/invocations", 404, {})
            self.run("body_limit", self.status, COMPLETE, 413, dict(example, prompt="x" * (2 * 1024 * 1024)))
            self.run("encoded_body", self.status, COMPLETE, 415, example, headers={"Content-Encoding": "identity"})
            self.run("one_sequence", self.status, COMPLETE, 400, dict(example, n=2))
            self.run("one_prompt", self.status, COMPLETE, 400, dict(example, prompt=["Hello", "World"]))
        self.run("reasoning_on", self.streaming, True)
        self.run("reasoning_off", self.streaming, False)
        self.run("multi_turn", self.history)
        self.run("json_schema", self.structured)
        self.run("mock_tool_exchange", self.tools)
        if cancel:
            self.run("disconnect", self.cancel)


def read_key(path: Path) -> str:
    """Read a private bearer credential without passing it through argv or the environment."""
    info = path.lstat()
    require(
        stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077 and info.st_uid == os.getuid(),
        "Use a private API key file",
    )
    token = path.read_text().strip()
    require(bool(token) and token.isascii() and token.isprintable() and " " not in token, "Invalid bearer token file")
    return token


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key-file", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--cancel", action="store_true", help="Introduce exactly one planned abort on an idle test replica"
    )
    parser.add_argument("--guards", action="store_true", help="Require the launcher's route, body and fan-out limits")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid TCP port")
    try:
        token = read_key(args.api_key_file)
    except CheckError as error:
        parser.error(str(error))
    with requests.Session() as session:
        session.trust_env = False
        probe = Probe(session, args.port)
        probe.exercise(token, cancel=args.cancel, guards=args.guards)
    passed = all(check["ok"] for check in probe.checks.values())
    print(json.dumps(dict(ok=passed, planned_aborts=int(args.cancel), checks=probe.checks), allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
