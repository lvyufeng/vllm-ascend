# SPDX-License-Identifier: Apache-2.0
"""Check the Nano supervisor without starting vLLM or requiring NPUs."""

import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples"
_SPEC = importlib.util.spec_from_file_location("supervise_mistral5", _EXAMPLE / "supervise_mistral5.py")
assert _SPEC is not None and _SPEC.loader is not None
supervise = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(supervise)


class FakeServe:
    """Launcher stand-in: ``alive`` holds the PIDs of currently running replicas."""

    def __init__(self):
        self.alive = set()
        self.start_calls = []
        self.stops = []
        self.next_pid = 100

    def owned_process(self, record):
        if record["pid"] in self.alive:
            return SimpleNamespace(pid=record["pid"])
        return None

    def start(self, args, state, key):
        record = {"pid": self.next_pid, "port": args.port}
        self.start_calls.append((args, state, key))
        self.alive.add(record["pid"])
        state.write_text(json.dumps(record))
        self.next_pid += 1
        return record

    def stop(self, proc):
        self.stops.append(proc.pid)
        self.alive.discard(proc.pid)

    def kill_current(self, state):
        record = json.loads(state.read_text())
        self.alive.discard(record["pid"])


def _state_dir() -> tempfile.TemporaryDirectory:
    directory = tempfile.TemporaryDirectory()
    os.chmod(directory.name, 0o700)
    return directory


def _args(model: Path) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        port=8000,
        seqs=32,
        blocks=4096,
        batch_tokens=8192,
        long_prefill_tokens=2048,
        prefill_interval=8,
        mtp=True,
    )


def _events(root: Path) -> list[str]:
    return [json.loads(line)["event"] for line in (root / "supervisor.log").read_text().splitlines()]


class TestSupervisor(unittest.TestCase):
    def test_backoff_is_capped(self):
        delays = [supervise.restart_delay(i, 5.0, 60.0) for i in range(6)]
        self.assertEqual(delays, [5.0, 10.0, 20.0, 40.0, 60.0, 60.0])

    def test_crash_restarts_with_backoff_and_keeps_arguments(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            args = _args(Path("/models/nano"))
            waits = []
            supervisor = supervise.Supervisor(
                root,
                args,
                serve_module=daemon,
                backoff_base=5.0,
                backoff_max=60.0,
                max_restarts=10,
                poll_interval=0.0,
                now=lambda: 0.0,
                wait=None,
            )

            def _wait(seconds):
                if seconds > 0:
                    waits.append(seconds)
                launches = len(daemon.start_calls)
                if launches <= 2:
                    # Crash the replica that was just started.
                    daemon.kill_current(root / "server.json")
                    return False
                supervisor.request_stop()
                return True

            supervisor._wait_fn = _wait
            self.assertEqual(supervisor.run(), 0)
            self.assertEqual(len(daemon.start_calls), 3)
            self.assertEqual(waits, [5.0, 10.0])
            # The final stop request (after a healthy third launch) is an
            # explicit stop of the current replica, not a crash restart.
            self.assertEqual(daemon.stops, [102])
            self.assertEqual(daemon.start_calls[0][0], args)
            self.assertEqual(daemon.start_calls[0][1], root.resolve() / "server.json")
            self.assertEqual(daemon.start_calls[0][2], root.resolve() / "api.key")
            events = _events(root)
            self.assertEqual(events.count("restart_scheduled"), 2)
            self.assertEqual(events.count("started"), 3)

    def test_deliberate_stop_is_not_restarted(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                now=lambda: 0.0,
            )

            def _wait(seconds):
                supervisor.request_stop()
                return True

            supervisor._wait_fn = _wait
            self.assertEqual(supervisor.run(), 0)
            self.assertEqual(len(daemon.start_calls), 1)
            self.assertEqual(daemon.stops, [100])
            self.assertEqual(_events(root).count("started"), 1)
            self.assertIn("stopped", _events(root))

    def test_existing_replica_refuses_to_start(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            daemon.alive.add(99)
            (root / "server.json").write_text(json.dumps({"pid": 99, "port": 8000}))
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                now=lambda: 0.0,
                wait=lambda seconds: False,
            )
            self.assertEqual(supervisor.run(), 1)
            self.assertEqual(daemon.start_calls, [])
            self.assertIn("start_refused", _events(root))

    def test_identity_mismatch_while_running_is_refused(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            daemon.alive.add(99)
            (root / "server.json").write_text(json.dumps({"pid": 99, "port": 8000}))
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                now=lambda: 0.0,
                wait=lambda seconds: False,
            )

            def _owned(record):
                raise RuntimeError("Server identity mismatch; refusing to manage this PID")

            daemon.owned_process = _owned
            self.assertEqual(supervisor.run(), 1)
            self.assertEqual(daemon.start_calls, [])

    def test_sigterm_of_child_is_treated_as_deliberate_stop(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            args = _args(Path("/models/nano"))
            supervisor = supervise.Supervisor(
                root,
                args,
                serve_module=daemon,
                poll_interval=0.0,
                now=lambda: 0.0,
                wait=lambda seconds: False,
            )

            def _reap(pid):
                return 15

            def _wait(seconds):
                # The launcher's guarded stop sends SIGTERM to the child.
                daemon.kill_current(root / "server.json")
                return False

            supervisor._wait_fn = _wait
            supervisor._reap = _reap
            self.assertEqual(supervisor.run(), 0)
            self.assertEqual(len(daemon.start_calls), 1)
            entries = [json.loads(line) for line in (root / "supervisor.log").read_text().splitlines()]
            self.assertIn("sigterm", [entry["reason"] for entry in entries if "reason" in entry])

    def test_restart_budget_ends_with_failure(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            waits = []
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                backoff_base=1.0,
                backoff_max=4.0,
                max_restarts=2,
                poll_interval=0.0,
                now=lambda: 0.0,
            )

            def _wait(seconds):
                if seconds > 0:
                    waits.append(seconds)
                daemon.kill_current(root / "server.json")
                return False

            supervisor._wait_fn = _wait
            self.assertEqual(supervisor.run(), 1)
            self.assertEqual(waits, [1.0, 2.0])
            self.assertEqual(len(daemon.start_calls), 3)
            self.assertIn("giving_up", _events(root))

    def test_log_redacts_credentials(self):
        with _state_dir() as directory:
            root = Path(directory)
            log = supervise.SupervisorLog(root / "supervisor.log")
            secret = "0123456789abcdef" * 4
            log.write(
                "note",
                detail=f"Authorization: Bearer {secret} and api_key={secret}",
                pid=123,
                ignored="not-allowed",
            )
            text = (root / "supervisor.log").read_text()
            self.assertNotIn(secret, text)
            self.assertNotIn("not-allowed", text)
            entry = json.loads(text)
            self.assertEqual(entry["event"], "note")
            self.assertEqual(entry["pid"], "123")
            self.assertNotIn("ignored", entry)
            self.assertEqual(os.stat(root / "supervisor.log").st_mode & 0o777, 0o600)

    def test_serve_arguments_pass_through(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory)
            for name in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                (model / name).touch()
            args = SimpleNamespace(
                model=model,
                port=8000,
                seqs=32,
                blocks=4096,
                batch_tokens=8192,
                long_prefill_tokens=2048,
                prefill_interval=8,
                mtp=True,
            )
            namespace = supervise.serve_namespace(args)
            self.assertEqual(
                vars(namespace),
                {
                    "model": model,
                    "port": 8000,
                    "seqs": 32,
                    "blocks": 4096,
                    "batch_tokens": 8192,
                    "long_prefill_tokens": 2048,
                    "prefill_interval": 8,
                    "mtp": True,
                },
            )
            with patch.object(supervise.serve.shutil, "which", return_value="/env/bin/vllm"):
                command = supervise.serve.serve_args(namespace)
            self.assertEqual(command[command.index("--max-num-seqs") + 1], "32")
            self.assertEqual(command[command.index("--num-gpu-blocks-override") + 1], "4096")
            self.assertEqual(command[command.index("--long-prefill-token-threshold") + 1], "2048")
            self.assertEqual(command[command.index("--prefill-schedule-interval") + 1], "8")
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")

    def test_second_supervisor_is_refused(self):
        with _state_dir() as directory:
            root = Path(directory)
            record = supervise.current_identity()
            (root / "supervisor.json").write_text(json.dumps(record))
            daemon = FakeServe()
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                now=lambda: 0.0,
                wait=lambda seconds: False,
            )
            self.assertEqual(supervisor.run(), 1)
            self.assertEqual(daemon.start_calls, [])
            self.assertIn("claim_refused", _events(root))

    def test_status_reports_owned_processes_only(self):
        with _state_dir() as directory:
            root = Path(directory)
            (root / "supervisor.json").write_text(json.dumps({"pid": 1, "created": 1.0, "cmdline": []}))
            fake_proc = SimpleNamespace(pid=os.getpid())
            with (
                patch.object(supervise, "owned_supervisor", return_value=fake_proc),
                patch.object(supervise.serve, "owned_process", return_value=None),
            ):
                self.assertEqual(supervise.status(root), 0)
            with (
                patch.object(supervise, "owned_supervisor", return_value=None),
                patch.object(supervise.serve, "owned_process", return_value=None),
            ):
                self.assertEqual(supervise.status(root), 1)

    def test_stop_refuses_busy_or_replaced_replica(self):
        with _state_dir() as directory:
            root = Path(directory)
            fake_proc = SimpleNamespace(pid=os.getpid())
            (root / "server.json").write_text(json.dumps({"pid": 100, "port": 8000}))
            with (
                patch.object(supervise, "owned_supervisor", return_value=fake_proc),
                patch.object(supervise.serve, "owned_process", return_value=SimpleNamespace(pid=100)),
            ):
                with self.assertRaises(supervise.SupervisorError):
                    supervise.stop_supervisor(root, expect_pid=101)
                with (
                    patch.object(supervise.serve, "snapshot", return_value={"idle": False}),
                    self.assertRaises(supervise.SupervisorError),
                ):
                    supervise.stop_supervisor(root, if_idle=True)

    def test_unrelated_pid_is_never_managed(self):
        record = {"pid": os.getpid(), "created": 0.0, "cmdline": ["/usr/bin/python3", "other.py"]}
        with self.assertRaisesRegex(supervise.SupervisorError, "identity mismatch"):
            supervise.owned_supervisor(record)
