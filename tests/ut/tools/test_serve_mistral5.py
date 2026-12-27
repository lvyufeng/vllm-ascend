# SPDX-License-Identifier: Apache-2.0
"""Check the Nano launcher without starting vLLM or requiring NPUs."""

import argparse
import importlib.util
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_SPEC = importlib.util.spec_from_file_location(
    "serve_mistral5", Path(__file__).resolve().parents[3] / "examples" / "serve_mistral5.py"
)
assert _SPEC is not None and _SPEC.loader is not None
serve = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(serve)


class TestNanoService(unittest.TestCase):
    def test_private_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                (root / name).touch()
            desc = root / "quant_model_description.json"
            desc.write_text(json.dumps({"model_quant_type": "W8A8_DYNAMIC"}))
            args = SimpleNamespace(
                model=root,
                port=8000,
                seqs=32,
                blocks=4096,
                batch_tokens=8192,
                long_prefill_tokens=512,
                prefill_interval=8,
                mtp=True,
            )
            key, state = root / "api.key", root / "server.json"
            with (
                patch.dict(
                    os.environ,
                    VLLM_API_KEY="inherited",
                    VLLM_DEBUG_LOG_API_SERVER_RESPONSE="True",
                    HCCL_OP_EXPANSION_MODE="AIV",
                ),
                patch.object(serve.shutil, "which", return_value="/env/bin/vllm"),
                patch.object(serve.socket, "socket"),
                patch.object(serve.subprocess, "Popen") as launch,
                patch.object(serve.psutil, "Process") as process,
            ):
                launch.return_value.pid = 1337
                process.return_value.create_time.return_value = 1
                serve.start(args, state, key)
                cmd, env = launch.call_args.args[0], launch.call_args.kwargs["env"]
                self.assertEqual(env["HCCL_OP_EXPANSION_MODE"], "AIV")
                args.prefix_caching = True
                serve.start(args, state, key)
                self.assertNotIn("HCCL_OP_EXPANSION_MODE", launch.call_args.kwargs["env"])
                self.assertEqual(os.environ["HCCL_OP_EXPANSION_MODE"], "AIV")
            auth_file = Path(cmd[cmd.index("--config") + 1])
            for path in (key, auth_file):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            token = key.read_text().strip()
            self.assertEqual(json.loads(auth_file.read_text()), {"api-key": [token]})
            self.assertNotIn("VLLM_API_KEY", env)
            self.assertNotIn("VLLM_DEBUG_LOG_API_SERVER_RESPONSE", env)
            self.assertEqual((env["VLLM_MAX_N_SEQUENCES"], env["VLLM_MAX_COMPLETION_PROMPTS"]), ("1", "1"))
            self.assertNotIn(token, state.read_text())
            self.assertNotIn(token, " ".join(cmd))
            self.assertEqual(cmd[cmd.index("--host") + 1], "127.0.0.1")
            self.assertEqual(cmd[cmd.index("--quantization") + 1], "ascend")
            self.assertEqual(cmd[cmd.index("--max-num-queued-reqs") + 1], "64")
            self.assertEqual(cmd[cmd.index("--prefill-schedule-interval") + 1], "8")
            self.assertEqual(json.loads(cmd[cmd.index("--speculative-config") + 1])["num_speculative_tokens"], 3)
            self.assertIn("--no-enable-prefix-caching", cmd)
            self.assertNotIn("--enable-prefix-caching", cmd)

    def test_prefix_caching_is_an_explicit_text_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                (root / name).touch()
            parser = argparse.ArgumentParser()
            serve.add_serve_options(parser)
            with patch.object(serve.shutil, "which", return_value="/env/bin/vllm"):
                default = serve.serve_args(parser.parse_args([directory]))
                enabled = serve.serve_args(parser.parse_args([directory, "--prefix-caching"]))
                self.assertEqual(
                    enabled,
                    ["--enable-prefix-caching" if arg == "--no-enable-prefix-caching" else arg for arg in default],
                )
                for other in ("--vision", "--kv-int8"):
                    with self.subTest(other=other), self.assertRaisesRegex(ValueError, "text-only mode with BF16 KV"):
                        serve.serve_args(parser.parse_args([directory, "--prefix-caching", other]))

    def test_kv_int8_switch_is_explicit_and_default_off(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                (root / name).touch()
            base = SimpleNamespace(
                model=root,
                port=8000,
                seqs=32,
                blocks=4096,
                batch_tokens=8192,
                long_prefill_tokens=512,
                prefill_interval=8,
                mtp=True,
                kv_int8=False,
            )
            with patch.object(serve.shutil, "which", return_value="/env/bin/vllm"):
                default_cmd = serve.serve_args(base)
                base.kv_int8 = True
                int8_cmd = serve.serve_args(base)
            self.assertNotIn("--kv-cache-dtype", default_cmd)
            self.assertEqual(int8_cmd[int8_cmd.index("--kv-cache-dtype") + 1], "int8")
            self.assertEqual(
                [a for a in int8_cmd if a != "--kv-cache-dtype" and a != "int8"],
                default_cmd,
            )

    def test_vision_launch_removes_language_model_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                (root / name).touch()
            desc = root / "quant_model_description.json"
            desc.write_text(json.dumps({"model_quant_type": "W8A8_DYNAMIC"}))
            args = SimpleNamespace(
                model=root,
                port=8000,
                seqs=16,
                blocks=2048,
                batch_tokens=8192,
                long_prefill_tokens=512,
                prefill_interval=8,
                mtp=False,
                vision=True,
            )
            with patch.object(serve.shutil, "which", return_value="/env/bin/vllm"):
                cmd = serve.serve_args(args)
            self.assertNotIn("--language-model-only", cmd)
            self.assertEqual(
                cmd[cmd.index("--middleware") + 1],
                "vllm_ascend.models.mistral5.serving.NanoVisionRoutes",
            )
            args.vision = False
            with patch.object(serve.shutil, "which", return_value="/env/bin/vllm"):
                text_cmd = serve.serve_args(args)
            self.assertIn("--language-model-only", text_cmd)
            self.assertEqual(
                text_cmd[text_cmd.index("--middleware") + 1],
                "vllm_ascend.models.mistral5.serving.NanoTextRoutes",
            )

    def test_unsafe_key_is_not_read(self):
        with tempfile.TemporaryDirectory() as directory:
            key = Path(directory) / "test-key"
            key.write_text("test")
            key.chmod(0o644)
            with self.assertRaises(ValueError):
                serve.private_config(key)
            key.chmod(0o600)
            symlink = key.with_name("api.key")
            symlink.symlink_to(key)
            with self.assertRaises(ValueError):
                serve.private_config(symlink)

    def test_unrelated_pid_is_never_managed(self):
        record = {"pid": os.getpid(), "created": 0.0, "argv": ["/env/bin/vllm", "serve", "/models/nano"]}
        with self.assertRaisesRegex(RuntimeError, "identity mismatch"):
            serve.owned_process(record)

    def test_idle_gauges_must_be_unambiguous_and_for_this_model(self):
        running = 'vllm:num_requests_running{model_name="nemochonk-nano",engine="0"} 0\n'
        other = (
            'vllm:num_requests_running{model_name="other"} 42\n'
            'vllm:num_requests_waiting{model_name="nemochonk-nano"} 0\n'
            'vllm:kv_cache_usage_perc{model_name="nemochonk-nano"} 0.25\n'
            'vllm:prefix_cache_hits_total{model_name="nemochonk-nano"} 7936\n'
            'vllm:prefix_cache_queries_total{model_name="nemochonk-nano"} 8011\n'
            'vllm:mm_cache_queries_total{model_name="nemochonk-nano"} 3\n'
            'vllm:mm_cache_hits_total{model_name="nemochonk-nano"} 1\n'
            'vllm:request_success_total{model_name="nemochonk-nano",finished_reason="error"} 2\n'
            'vllm:admission_rejections_total{model_name="nemochonk-nano",reason="max_num_queued_tokens"} 3\n'
        )
        values = serve.parse_metrics(running + other)
        self.assertEqual(values["num_requests_running"], 0)
        self.assertEqual((values["prefix_cache_hits_total"], values["prefix_cache_queries_total"]), (7936, 8011))
        self.assertEqual((values["mm_cache_hits_total"], values["mm_cache_queries_total"]), (1, 3))
        self.assertEqual(values["finished_error_total"], 2)
        self.assertEqual(values["rejected_max_num_queued_tokens_total"], 3)
        for bad in ("", running + running, running.replace("} 0", "} NaN"), running.replace("} 0", "} -1")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                serve.parse_metrics(bad + other)

    def test_checked_stop_never_signals_a_busy_or_replaced_replica(self):
        with tempfile.TemporaryDirectory() as directory:
            state = Path(directory) / "server.json"
            state.write_text(json.dumps({"pid": 123, "port": 8000}))
            for pid, busy in (
                (123, "num_requests_running"),
                (123, "num_requests_waiting"),
                (123, "kv_cache_usage_perc"),
                (124, None),
            ):
                args = ["nano", "--state-dir", directory, "stop", "--if-idle", "--expect-pid", str(pid)]
                with (
                    self.subTest(pid=pid, busy=busy),
                    patch("sys.argv", args),
                    patch("sys.stderr"),
                    patch.object(serve.os, "umask"),
                    patch.object(serve, "owned_process", return_value=SimpleNamespace(pid=123)),
                    patch.object(serve, "stop") as stop,
                    patch.object(serve.requests, "Session") as session,
                ):
                    response = session.return_value.__enter__.return_value.get.return_value
                    response.status_code = 200
                    response.text = "".join(
                        f'vllm:{key}{{model_name="nemochonk-nano"}} {int(key == busy)}\n' for key in serve.IDLE_GAUGES
                    )
                    with self.assertRaises(SystemExit) as error:
                        serve.main()
                    self.assertNotEqual(error.exception.code, 0)
                    stop.assert_not_called()
