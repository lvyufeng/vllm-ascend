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


class FakeProc:
    """Process stand-in with psutil-like identity and signal methods."""

    def __init__(
        self,
        pid,
        *,
        created=1.0,
        name="VLLM::EngineCore",
        cmdline=None,
        alive=True,
        exit_on_term=True,
        exit_on_kill=True,
        children=None,
    ):
        self.pid = pid
        self.created = created
        self.name_value = name
        self.cmdline_value = list(cmdline or ["vllm", "serve"])
        self.alive = alive
        self.exit_on_term = exit_on_term
        self.exit_on_kill = exit_on_kill
        self.children_list = list(children or [])
        self.terminated = 0
        self.killed = 0

    def name(self):
        return self.name_value

    def cmdline(self):
        return list(self.cmdline_value)

    def create_time(self):
        return self.created

    def status(self):
        return supervise.psutil.STATUS_RUNNING if self.alive else supervise.psutil.STATUS_ZOMBIE

    def is_running(self):
        return self.alive

    def children(self, recursive=True):
        return list(self.children_list)

    def terminate(self):
        self.terminated += 1
        if self.exit_on_term:
            self.alive = False

    def kill(self):
        self.killed += 1
        if self.exit_on_kill:
            self.alive = False

    def identity(self):
        return {
            "pid": self.pid,
            "created": self.created,
            "name": self.name_value,
            "cmdline": list(self.cmdline_value),
        }


class FakeServe:
    """Launcher stand-in: ``alive`` holds the PIDs of currently running replicas."""

    def __init__(self):
        self.alive = set()
        self.start_calls = []
        self.stops = []
        self.next_pid = 100
        self.procs = {}

    def owned_process(self, record):
        if record["pid"] in self.alive:
            return self.procs.get(record["pid"], SimpleNamespace(pid=record["pid"]))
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
            self.assertIn("replica_exited", events)
            self.assertNotIn("orphan_reap_started", events)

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
                kv_int8=False,
                vision=False,
                prefix_caching=False,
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
                    "kv_int8": False,
                    "vision": False,
                    "prefix_caching": False,
                },
            )
            with patch.object(supervise.serve.shutil, "which", return_value="/env/bin/vllm"):
                command = supervise.serve.serve_args(namespace)
            self.assertEqual(command[command.index("--max-num-seqs") + 1], "32")
            self.assertEqual(command[command.index("--num-gpu-blocks-override") + 1], "4096")
            self.assertEqual(command[command.index("--long-prefill-token-threshold") + 1], "2048")
            self.assertEqual(command[command.index("--prefill-schedule-interval") + 1], "8")
            self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")

    def test_detached_start_preserves_server_profile(self):
        parser = supervise.build_parser()
        root = Path("/tmp/nano")
        for flag in ("--vision", "--kv-int8", "--prefix-caching", "--no-mtp"):
            with self.subTest(flag=flag):
                start = parser.parse_args(["--state-dir", str(root), "start", "/models/nano", flag])
                run = parser.parse_args(supervise._run_command(start, root)[2:])
                self.assertEqual(run.action, "run")
                self.assertEqual(supervise.serve_namespace(run), supervise.serve_namespace(start))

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
            (root / "supervisor.json").write_text(json.dumps({"pid": 99}))
            (root / "server.json").write_text(json.dumps({"pid": 100, "port": 8000}))
            with (
                patch.object(supervise, "owned_supervisor", return_value=fake_proc),
                patch.object(supervise.serve, "owned_process", return_value=SimpleNamespace(pid=100)),
            ):
                with self.assertRaisesRegex(supervise.SupervisorError, "Different server PID"):
                    supervise.stop_supervisor(root, expect_pid=101)
                with (
                    patch.object(supervise.serve, "snapshot", return_value={"idle": False}),
                    self.assertRaisesRegex(supervise.SupervisorError, "Server is busy"),
                ):
                    supervise.stop_supervisor(root, if_idle=True)

    def test_supervisor_exit_does_not_imply_successful_drain(self):
        with _state_dir() as directory:
            root = Path(directory)
            parent = FakeProc(99)
            server = FakeProc(100)
            worker = FakeProc(101)
            (root / "server.json").write_text(json.dumps({"pid": 100}))
            (root / "supervisor.json").write_text(json.dumps({"pid": 99, "descendants": [worker.identity()]}))
            for live_server, live_worker, error in (
                (server, None, "Server still running"),
                (None, worker, "worker still running"),
                (None, None, None),
            ):
                with (
                    self.subTest(error=error),
                    patch.object(supervise, "owned_supervisor", return_value=parent),
                    patch.object(supervise.serve, "owned_process", side_effect=[server, live_server]),
                    patch.object(supervise.serve, "snapshot", return_value={"idle": True}),
                    patch.object(supervise.psutil, "wait_procs", return_value=([parent], [])),
                    patch.object(supervise, "_descendant_process", return_value=(live_worker, "ok")),
                ):
                    if error:
                        with self.assertRaisesRegex(supervise.SupervisorError, error):
                            supervise.stop_supervisor(root, expect_pid=100, if_idle=True)
                    else:
                        self.assertEqual(supervise.stop_supervisor(root, expect_pid=100, if_idle=True), 0)

    def test_unrelated_pid_is_never_managed(self):
        record = {"pid": os.getpid(), "created": 0.0, "cmdline": ["/usr/bin/python3", "other.py"]}
        with self.assertRaisesRegex(supervise.SupervisorError, "identity mismatch"):
            supervise.owned_supervisor(record)

    def test_orphan_identity_mismatch_is_skipped_without_signals(self):
        with _state_dir() as directory:
            root = Path(directory)
            supervisor = supervise.Supervisor(root, _args(Path("/models/nano")), serve_module=FakeServe())
            created_changed = FakeProc(301, created=2.0)
            cmdline_changed = FakeProc(302, cmdline=["vllm", "other"])
            records = [
                {"pid": 301, "created": 1.0, "name": "VLLM::EngineCore", "cmdline": ["vllm", "serve"]},
                {"pid": 302, "created": 1.0, "name": "VLLM::EngineCore", "cmdline": ["vllm", "serve"]},
            ]
            procs = {301: created_changed, 302: cmdline_changed}
            with patch.object(supervise.psutil, "Process", side_effect=lambda pid: procs[pid]):
                ok, remaining = supervisor._reap_orphans(records)
            self.assertTrue(ok)
            self.assertEqual(remaining, [])
            self.assertEqual((created_changed.terminated, created_changed.killed), (0, 0))
            self.assertEqual((cmdline_changed.terminated, cmdline_changed.killed), (0, 0))
            entries = [json.loads(line) for line in (root / "supervisor.log").read_text().splitlines()]
            skipped = [entry for entry in entries if entry["event"] == "orphan_skipped"]
            self.assertEqual([entry["pid"] for entry in skipped], ["301", "302"])
            self.assertTrue(all(entry["reason"] == "identity" for entry in skipped))
            self.assertFalse(any(entry["event"] == "orphan_signal" for entry in entries))

    def test_orphan_already_exited_is_skipped(self):
        with _state_dir() as directory:
            root = Path(directory)
            supervisor = supervise.Supervisor(root, _args(Path("/models/nano")), serve_module=FakeServe())
            records = [
                {"pid": 401, "created": 1.0, "name": "VLLM::EngineCore", "cmdline": ["vllm", "serve"]},
                {"pid": 402, "created": 1.0, "name": "VLLM::Worker_TP0", "cmdline": ["vllm", "serve"]},
            ]
            zombie = FakeProc(402, alive=False)

            def _lookup(pid):
                if pid == 401:
                    raise supervise.psutil.NoSuchProcess(pid)
                return zombie

            with patch.object(supervise.psutil, "Process", side_effect=_lookup):
                ok, remaining = supervisor._reap_orphans(records)
            self.assertTrue(ok)
            self.assertEqual(remaining, [])
            self.assertEqual((zombie.terminated, zombie.killed), (0, 0))
            entries = [json.loads(line) for line in (root / "supervisor.log").read_text().splitlines()]
            skipped = [entry for entry in entries if entry["event"] == "orphan_skipped"]
            self.assertEqual([entry["reason"] for entry in skipped], ["exited", "exited"])
            self.assertFalse(any(entry["event"] == "orphan_signal" for entry in entries))

    def test_matched_orphans_are_terminated_then_killed(self):
        with _state_dir() as directory:
            root = Path(directory)
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=FakeServe(),
                orphan_timeout=0.0,
                orphan_poll_interval=0.0,
                orphan_now=lambda: 0.0,
                orphan_sleep=lambda seconds: None,
            )
            graceful = FakeProc(201, name="VLLM::EngineCore", exit_on_term=True)
            stubborn = FakeProc(202, name="VLLM::Worker_TP0", exit_on_term=False, exit_on_kill=True)
            procs = {201: graceful, 202: stubborn}
            with patch.object(supervise.psutil, "Process", side_effect=lambda pid: procs[pid]):
                ok, remaining = supervisor._reap_orphans([graceful.identity(), stubborn.identity()])
            self.assertTrue(ok)
            self.assertEqual(remaining, [])
            self.assertEqual((graceful.terminated, graceful.killed), (1, 0))
            self.assertEqual((stubborn.terminated, stubborn.killed), (1, 1))
            entries = [json.loads(line) for line in (root / "supervisor.log").read_text().splitlines()]
            signals = [(entry["pid"], entry["signal"]) for entry in entries if entry["event"] == "orphan_signal"]
            self.assertEqual(signals, [("201", "SIGTERM"), ("202", "SIGTERM"), ("202", "SIGKILL")])
            reaped = [(entry["pid"], entry["signal"]) for entry in entries if entry["event"] == "orphan_reaped"]
            self.assertEqual(reaped, [("201", "SIGTERM"), ("202", "SIGKILL")])
            self.assertIn("orphans_reaped", [entry["event"] for entry in entries])

    def test_crash_reaps_orphans_before_restart(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            daemon.next_pid = 100
            orphan = FakeProc(150, name="VLLM::EngineCore", exit_on_term=True)
            daemon.procs[100] = FakeProc(100, children=[orphan])
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                backoff_base=5.0,
                poll_interval=0.0,
                now=lambda: 0.0,
                orphan_timeout=0.0,
                orphan_poll_interval=0.0,
                orphan_now=lambda: 0.0,
                orphan_sleep=lambda seconds: None,
                identity_fn=lambda: {"pid": os.getpid(), "created": 2.0, "cmdline": ["supervise"]},
                existing_supervisor_fn=lambda record: None,
            )

            def _wait(seconds):
                if len(daemon.start_calls) == 1:
                    if seconds == 0:
                        daemon.kill_current(root / "server.json")
                    return False
                supervisor.request_stop()
                return True

            supervisor._wait_fn = _wait
            with patch.object(
                supervise.psutil,
                "Process",
                side_effect=lambda pid: orphan if pid == 150 else (_ for _ in ()).throw(AssertionError(pid)),
            ):
                self.assertEqual(supervisor.run(), 0)
            self.assertEqual(len(daemon.start_calls), 2)
            self.assertEqual((orphan.terminated, orphan.killed), (1, 0))
            entries = [json.loads(line) for line in (root / "supervisor.log").read_text().splitlines()]
            events = [entry["event"] for entry in entries]
            order = [
                "replica_exited",
                "orphan_reap_started",
                "orphan_signal",
                "orphan_reaped",
                "orphans_reaped",
                "restart_scheduled",
            ]
            positions = [events.index(event) for event in order]
            self.assertEqual(positions, sorted(positions))
            starts = [index for index, event in enumerate(events) if event == "started"]
            self.assertEqual(len(starts), 2)
            self.assertLess(positions[-1], starts[1])

    def test_orphan_reap_failure_aborts_restart(self):
        with _state_dir() as directory:
            root = Path(directory)
            daemon = FakeServe()
            daemon.next_pid = 100
            survivor = FakeProc(150, name="VLLM::EngineCore", exit_on_term=False, exit_on_kill=False)
            daemon.procs[100] = FakeProc(100, children=[survivor])
            supervisor = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=daemon,
                poll_interval=0.0,
                now=lambda: 0.0,
                orphan_timeout=0.0,
                orphan_poll_interval=0.0,
                orphan_now=lambda: 0.0,
                orphan_sleep=lambda seconds: None,
                identity_fn=lambda: {"pid": os.getpid(), "created": 2.0, "cmdline": ["supervise"]},
                existing_supervisor_fn=lambda record: None,
            )

            def _wait(seconds):
                if len(daemon.start_calls) == 1 and seconds == 0:
                    daemon.kill_current(root / "server.json")
                return False

            supervisor._wait_fn = _wait
            with patch.object(supervise.psutil, "Process", side_effect=lambda pid: survivor):
                self.assertEqual(supervisor.run(), 1)
            self.assertEqual(len(daemon.start_calls), 1)
            self.assertEqual((survivor.terminated, survivor.killed), (1, 1))
            events = _events(root)
            self.assertIn("orphan_reap_failed", events)
            self.assertIn("restart_refused", events)
            self.assertNotIn("restart_scheduled", events)
            record = json.loads((root / "supervisor.json").read_text())
            self.assertEqual(record["descendants"], [survivor.identity()])

    def test_descendants_survive_supervisor_restart(self):
        with _state_dir() as directory:
            root = Path(directory)
            pending = {
                "pid": 150,
                "created": 1.0,
                "name": "VLLM::EngineCore",
                "cmdline": ["vllm", "serve"],
            }
            (root / "supervisor.json").write_text(
                json.dumps(
                    {
                        "pid": 999999,
                        "created": 1.0,
                        "cmdline": ["old-supervisor"],
                        "descendants": [pending],
                    }
                )
            )
            identity = lambda: {"pid": os.getpid(), "created": 2.0, "cmdline": ["new-supervisor"]}
            first = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=FakeServe(),
                identity_fn=identity,
                existing_supervisor_fn=lambda record: None,
            )
            first._claim()
            record = json.loads((root / "supervisor.json").read_text())
            self.assertEqual(record["descendants"], [pending])
            first._release()
            self.assertTrue((root / "supervisor.json").exists())

            second = supervise.Supervisor(
                root,
                _args(Path("/models/nano")),
                serve_module=FakeServe(),
                identity_fn=identity,
                existing_supervisor_fn=lambda record: None,
            )
            second._claim()
            self.assertEqual(second._record["descendants"], [pending])
            second._set_descendants([])
            second._release()
            self.assertFalse((root / "supervisor.json").exists())
