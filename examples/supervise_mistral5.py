# SPDX-License-Identifier: Apache-2.0
"""Supervise one loopback-only Nano server and restart it after crashes.

Activate the vLLM/CANN environment first. Example:
    python examples/supervise_mistral5.py --state-dir ~/nano start /models/nano
    python examples/supervise_mistral5.py --state-dir ~/nano status
    python examples/supervise_mistral5.py --state-dir ~/nano stop --if-idle

The launcher owns process identity, argument construction and private
credentials. This wrapper only decides when to start or stop a replica. It
never reads, copies or prints the API key and never signals a process that it
did not start through the launcher.
"""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil
import regex as re

DEFAULT_BACKOFF_BASE = 5.0
DEFAULT_BACKOFF_MAX = 300.0
DEFAULT_MAX_RESTARTS = 5
DEFAULT_RESTART_WINDOW = 1800.0
DEFAULT_STABLE_SECONDS = 600.0
DEFAULT_POLL_INTERVAL = 1.0
DEFAULT_STOP_TIMEOUT = 180.0
DEFAULT_REAP_TIMEOUT = 30.0
DEFAULT_MAX_DESCENDANTS = 64

_LOG_FIELDS = frozenset(
    {
        "attempt",
        "count",
        "delay",
        "detail",
        "name",
        "pid",
        "reason",
        "restarts",
        "signal",
        "state",
        "supervisor_pid",
        "window",
    }
)
_SECRET_PATTERNS = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s,;\"']+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(api[_-]?key\s*[\"']?\s*[:=]\s*[\"']?)[^\s,;\"'}]+"), r"\1[REDACTED]"),
    (re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+"), r"\1[REDACTED]"),
    (re.compile(r"\b[0-9a-fA-F]{32,}\b"), "[REDACTED]"),
)


def _load_serve():
    path = Path(__file__).resolve().with_name("serve_mistral5.py")
    spec = importlib.util.spec_from_file_location("_nano_supervise_launcher", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the launcher from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


serve = _load_serve()


class SupervisorError(RuntimeError):
    """A safe operation was refused because state did not match ownership."""


def redact(text: str) -> str:
    """Remove credentials before anything reaches the supervisor log."""
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class SupervisorLog:
    """Append-only event log with a fixed field whitelist and redaction.

    Only structured events from this module are accepted. Callers cannot pass
    prompt text, generated output or arbitrary request fields by accident, and
    anything resembling a credential is redacted a second time on the way out.
    """

    def __init__(self, path: Path):
        self.path = path

    def write(self, event: str, **fields) -> None:
        entry = {"ts": round(time.time(), 3), "event": event}
        for name, value in fields.items():
            if name in _LOG_FIELDS:
                entry[name] = redact(str(value))
        line = json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n"
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(self.path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            os.write(fd, line.encode())
        finally:
            os.close(fd)


def current_identity() -> dict:
    proc = psutil.Process()
    return {"pid": proc.pid, "created": proc.create_time(), "cmdline": proc.cmdline()}


def owned_supervisor(record: dict) -> psutil.Process | None:
    """Never signal a PID unless it is still the supervisor recorded on disk."""
    try:
        proc = psutil.Process(record["pid"])
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None
        if (
            proc.create_time() != record["created"]
            or proc.uids().real != os.getuid()
            or proc.cmdline() != record["cmdline"]
        ):
            raise SupervisorError("Supervisor identity mismatch; refusing to manage this PID")
        return proc
    except (psutil.NoSuchProcess, ProcessLookupError):
        return None


def collect_descendants(proc: psutil.Process, limit: int = DEFAULT_MAX_DESCENDANTS) -> list[dict]:
    """Snapshot identity of the server's descendants, never selected by name."""
    records: list[dict] = []
    if limit <= 0:
        return records
    try:
        children = proc.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return records
    for child in children:
        if len(records) >= limit:
            break
        if child.pid in (os.getpid(), proc.pid):
            continue
        try:
            if child.status() == psutil.STATUS_ZOMBIE:
                continue
            records.append(
                {
                    "pid": child.pid,
                    "created": child.create_time(),
                    "name": child.name(),
                    "cmdline": child.cmdline(),
                }
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return records


def _descendant_process(entry: dict) -> tuple[psutil.Process | None, str]:
    """Return the recorded descendant only if its full identity still matches."""
    if not isinstance(entry, dict):
        return None, "identity"
    try:
        proc = psutil.Process(entry["pid"])
        if proc.status() == psutil.STATUS_ZOMBIE:
            return None, "exited"
        if proc.create_time() != entry["created"]:
            return None, "identity"
        if proc.name() != entry["name"]:
            return None, "identity"
        if proc.cmdline() != entry["cmdline"]:
            return None, "identity"
        return proc, "ok"
    except psutil.NoSuchProcess:
        return None, "exited"
    except (psutil.AccessDenied, KeyError, TypeError):
        return None, "identity"


def restart_delay(consecutive: int, base: float, maximum: float) -> float:
    """Exponential backoff with a hard ceiling; the first retry waits ``base``."""
    return min(maximum, base * (2 ** min(consecutive, 32)))


def serve_namespace(args) -> argparse.Namespace:
    """Select exactly the options understood by ``serve_mistral5.py start``."""
    return argparse.Namespace(
        model=args.model,
        port=args.port,
        seqs=args.seqs,
        blocks=args.blocks,
        batch_tokens=args.batch_tokens,
        long_prefill_tokens=args.long_prefill_tokens,
        prefill_interval=args.prefill_interval,
        mtp=args.mtp,
        kv_int8=args.kv_int8,
        vision=args.vision,
        prefix_caching=args.prefix_caching,
    )


def _read_record(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise SupervisorError(f"Cannot read {path.name}; inspect the state directory") from error


def _write_record(path: Path, record: dict) -> None:
    temp = path.with_suffix(path.suffix + ".new")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(temp, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, json.dumps(record, indent=2, sort_keys=True).encode())
    finally:
        os.close(fd)
    temp.replace(path)


class Supervisor:
    """Run one supervised replica until it is stopped or the retry budget ends."""

    def __init__(
        self,
        state_dir: Path,
        serve_args: argparse.Namespace,
        *,
        serve_module=None,
        backoff_base: float = DEFAULT_BACKOFF_BASE,
        backoff_max: float = DEFAULT_BACKOFF_MAX,
        max_restarts: int = DEFAULT_MAX_RESTARTS,
        restart_window: float = DEFAULT_RESTART_WINDOW,
        stable_seconds: float = DEFAULT_STABLE_SECONDS,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        orphan_timeout: float = DEFAULT_REAP_TIMEOUT,
        max_descendants: int = DEFAULT_MAX_DESCENDANTS,
        orphan_poll_interval: float = 0.1,
        now=time.monotonic,
        orphan_now=time.monotonic,
        orphan_sleep=time.sleep,
        wait=None,
        identity_fn=current_identity,
        existing_supervisor_fn=owned_supervisor,
    ):
        self.root = Path(state_dir).resolve()
        self.state = self.root / "server.json"
        self.key = self.root / "api.key"
        self.supervisor_state = self.root / "supervisor.json"
        self.log = SupervisorLog(self.root / "supervisor.log")
        self.serve = serve_module if serve_module is not None else serve
        self.serve_args = serve_args
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.max_restarts = max_restarts
        self.restart_window = restart_window
        self.stable_seconds = stable_seconds
        self.poll_interval = poll_interval
        self.orphan_timeout = orphan_timeout
        self.max_descendants = max_descendants
        self.orphan_poll_interval = orphan_poll_interval
        self._now = now
        self._orphan_now = orphan_now
        self._orphan_sleep = orphan_sleep
        self._wait_fn = wait
        self._identity = identity_fn
        self._existing_supervisor = existing_supervisor_fn
        self._stop_event = threading.Event()
        self._stop_requested = False
        self._claimed = False
        self._record: dict = {}

    def request_stop(self) -> None:
        self._stop_requested = True
        self._stop_event.set()

    def _check_stop(self) -> bool:
        return self._stop_requested or self._stop_event.is_set()

    def _wait(self, seconds: float) -> bool:
        if self._wait_fn is not None:
            return bool(self._wait_fn(seconds))
        return self._stop_event.wait(seconds)

    def _log(self, event: str, **fields) -> None:
        self.log.write(event, **fields)

    def _claim(self) -> None:
        if self.root.exists() and self.root.stat().st_uid != os.getuid():
            raise SupervisorError("State directory is not owned by this user")
        with (self.root / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            record = _read_record(self.supervisor_state)
            pending: list[dict] = []
            if record:
                existing = self._existing_supervisor(record)
                if existing is not None:
                    raise SupervisorError(f"Supervisor already running: PID {existing.pid}")
                if isinstance(record.get("descendants"), list):
                    pending = record["descendants"]
            new_record = self._identity()
            new_record["descendants"] = pending
            _write_record(self.supervisor_state, new_record)
            self._record = new_record
            self._claimed = True

    def _release(self) -> None:
        if not self._claimed:
            return
        self._claimed = False
        if self._record.get("descendants"):
            # Keep the record so the next supervisor can reap any orphan that
            # could not be cleaned up before this one exited.
            return
        try:
            record = _read_record(self.supervisor_state)
            if record.get("pid") == os.getpid():
                self.supervisor_state.unlink(missing_ok=True)
        except (OSError, SupervisorError):
            pass

    def _set_descendants(self, records: list[dict]) -> None:
        unique: dict[int, dict] = {}
        for record in records:
            if isinstance(record, dict) and isinstance(record.get("pid"), int):
                unique.setdefault(
                    record["pid"],
                    {
                        "pid": record["pid"],
                        "created": record.get("created"),
                        "name": record.get("name"),
                        "cmdline": record.get("cmdline"),
                    },
                )
        ordered = sorted(unique.values(), key=lambda item: item["pid"])
        if ordered == self._record.get("descendants", []):
            return
        if not self._record:
            self._record["descendants"] = ordered
            return
        self._record["descendants"] = ordered
        if self._claimed:
            try:
                _write_record(self.supervisor_state, self._record)
            except OSError as error:
                self._log("state_write_failed", detail=str(error))

    def _refresh_descendants(self, proc) -> None:
        try:
            records = collect_descendants(proc, self.max_descendants)
        except (AttributeError, TypeError, OSError):
            return
        self._set_descendants(records)

    def _orphan_alive(self, proc) -> bool:
        try:
            if not proc.is_running():
                return False
            return proc.status() != psutil.STATUS_ZOMBIE
        except (psutil.NoSuchProcess, ProcessLookupError):
            return False
        except (psutil.AccessDenied, OSError):
            return True

    def _wait_orphans(self, tracked: list[tuple[dict, object]], timeout: float) -> list[tuple[dict, object]]:
        if not tracked:
            return []
        deadline = self._orphan_now() + max(0.0, timeout)
        remaining = list(tracked)
        while True:
            remaining = [(record, proc) for record, proc in remaining if self._orphan_alive(proc)]
            if not remaining:
                return []
            if self._orphan_now() >= deadline:
                return remaining
            self._orphan_sleep(self.orphan_poll_interval)

    def _reap_orphans(self, records: list[dict]) -> tuple[bool, list[dict]]:
        """Terminate recorded descendants after re-checking their identity.

        Returns ``(ok, remaining)``. ``remaining`` contains only records whose
        process could not be confirmed gone and must be persisted for a later
        retry. Records that no longer match are skipped, never signalled.
        """
        if not records:
            return True, []
        self._log("orphan_reap_started", count=len(records))
        tracked: list[tuple[dict, object]] = []
        seen: set[int] = set()
        for record in records:
            pid = record.get("pid") if isinstance(record, dict) else None
            if not isinstance(pid, int) or pid <= 1 or pid == os.getpid() or pid in seen:
                self._log("orphan_skipped", pid=pid, reason="identity_mismatch")
                continue
            seen.add(pid)
            proc, reason = _descendant_process(record)
            if proc is None:
                event = "orphan_skipped"
                self._log(event, pid=pid, reason=reason)
                continue
            try:
                proc.terminate()
            except (psutil.NoSuchProcess, ProcessLookupError):
                self._log("orphan_skipped", pid=pid, reason="exited")
                continue
            except (psutil.Error, OSError):
                self._log("orphan_skipped", pid=pid, reason="signal_failed")
                tracked.append((record, proc))
                continue
            self._log("orphan_signal", pid=pid, signal="SIGTERM")
            tracked.append((record, proc))

        remaining = self._wait_orphans(tracked, self.orphan_timeout)
        alive_ids = {record["pid"] for record, _ in remaining}
        for record, _ in tracked:
            if record["pid"] not in alive_ids:
                self._log("orphan_reaped", pid=record["pid"], signal="SIGTERM")

        kill_tracked: list[tuple[dict, object]] = []
        for record, proc in remaining:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, ProcessLookupError):
                self._log("orphan_reaped", pid=record["pid"], signal="SIGTERM")
                continue
            except (psutil.Error, OSError):
                self._log("orphan_reap_failed", pid=record["pid"], reason="signal_failed")
                kill_tracked.append((record, proc))
                continue
            self._log("orphan_signal", pid=record["pid"], signal="SIGKILL")
            kill_tracked.append((record, proc))

        still = self._wait_orphans(kill_tracked, self.orphan_timeout)
        still_ids = {record["pid"] for record, _ in still}
        remaining_records: list[dict] = []
        for record, _ in kill_tracked:
            if record["pid"] in still_ids:
                self._log("orphan_reap_failed", pid=record["pid"], reason="still_alive")
                remaining_records.append(record)
            else:
                self._log("orphan_reaped", pid=record["pid"], signal="SIGKILL")
        ok = not remaining_records
        if ok:
            self._log("orphans_reaped", count=len(tracked))
        return ok, remaining_records

    def _launch(self, orphans: list[dict] | None = None) -> dict | None:
        with (self.root / "control.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if self._check_stop():
                return None
            record = _read_record(self.state)
            if record:
                try:
                    existing = self.serve.owned_process(record)
                except Exception as error:  # launcher raises on PID reuse
                    raise SupervisorError(str(error)) from error
                if existing is not None:
                    raise SupervisorError(f"Already running: PID {existing.pid}")
            if orphans:
                ok, remaining = self._reap_orphans(orphans)
                self._set_descendants(remaining)
                if not ok:
                    raise SupervisorError("Orphan cleanup incomplete; refusing to start")
            return self.serve.start(self.serve_args, self.state, self.key)

    def _reap(self, pid: int) -> int | None:
        try:
            waited, status = os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            return None
        if waited != pid:
            return None
        return status

    def _stop_child(self, record: dict) -> int:
        try:
            proc = self.serve.owned_process(record)
        except Exception as error:
            self._log("stop_refused", detail=str(error))
            return 1
        if proc is None:
            self._reap(record["pid"])
            self._log("stopped", pid=record["pid"], reason="already-exited")
            return 0
        try:
            self.serve.stop(proc)
        except Exception as error:
            self._log("stop_failed", pid=record["pid"], detail=str(error))
            return 1
        finally:
            self._reap(record["pid"])
        self._log("stopped", pid=record["pid"], reason="requested")
        return 0

    def _loop(self) -> int:
        pending_orphans: list[dict] = list(self._record.get("descendants", []))
        try:
            record = self._launch(pending_orphans)
        except SupervisorError as error:
            self._log("start_refused", detail=str(error))
            return 1
        if record is None:
            self._log("stopped", reason="before-start")
            return 0
        self._log("started", pid=record["pid"])
        started_at = self._now()
        consecutive = 0
        crashes: list[float] = []
        while True:
            if self._check_stop():
                return self._stop_child(record)
            try:
                alive = self.serve.owned_process(record)
            except Exception as error:
                self._log("identity_mismatch", pid=record["pid"], detail=str(error))
                return 1
            if alive:
                self._refresh_descendants(alive)
                self._wait(self.poll_interval)
                continue
            status = self._reap(record["pid"])
            if self._check_stop():
                self._set_descendants([])
                self._log("stopped", pid=record["pid"], reason="exit-observed")
                return 0
            if status is not None and os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGTERM:
                # The launcher's guarded ``stop`` sends SIGTERM. Treat that as
                # a deliberate stop rather than a crash to be restarted.
                self._set_descendants([])
                self._log("stopped", pid=record["pid"], reason="sigterm")
                return 0
            orphans = list(self._record.get("descendants", []))
            self._log("replica_exited", pid=record["pid"], count=len(orphans))
            if orphans:
                ok, remaining = self._reap_orphans(orphans)
                self._set_descendants(remaining)
                if not ok:
                    self._log("restart_refused", pid=record["pid"], reason="orphans_alive")
                    return 1
            lived = self._now() - started_at
            if lived >= self.stable_seconds:
                consecutive = 0
                crashes.clear()
            now = self._now()
            crashes = [stamp for stamp in crashes if now - stamp < self.restart_window]
            if len(crashes) >= self.max_restarts:
                self._log(
                    "giving_up",
                    pid=record["pid"],
                    restarts=len(crashes),
                    window=self.restart_window,
                )
                return 1
            crashes.append(now)
            delay = restart_delay(consecutive, self.backoff_base, self.backoff_max)
            consecutive += 1
            self._log(
                "restart_scheduled",
                pid=record["pid"],
                attempt=consecutive,
                delay=f"{delay:.3f}",
            )
            if self._wait(delay) or self._check_stop():
                self._log("stopped", pid=record["pid"], reason="during-backoff")
                return 0
            try:
                orphans = list(self._record.get("descendants", []))
                record = self._launch(orphans)
            except SupervisorError as error:
                self._log("restart_refused", detail=str(error))
                return 1
            if record is None:
                self._log("stopped", reason="during-backoff")
                return 0
            self._set_descendants([])
            self._log("started", pid=record["pid"], attempt=consecutive)
            started_at = self._now()

    def run(self) -> int:
        try:
            self._claim()
        except SupervisorError as error:
            self._log("claim_refused", detail=str(error))
            return 1
        try:
            return self._loop()
        finally:
            self._release()


def _add_supervisor_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backoff-base", type=float, default=DEFAULT_BACKOFF_BASE)
    parser.add_argument("--backoff-max", type=float, default=DEFAULT_BACKOFF_MAX)
    parser.add_argument("--max-restarts", type=int, default=DEFAULT_MAX_RESTARTS)
    parser.add_argument("--restart-window", type=float, default=DEFAULT_RESTART_WINDOW)
    parser.add_argument("--stable-seconds", type=float, default=DEFAULT_STABLE_SECONDS)
    parser.add_argument("--poll-interval", type=float, default=DEFAULT_POLL_INTERVAL)
    parser.add_argument("--orphan-timeout", type=float, default=DEFAULT_REAP_TIMEOUT)
    parser.add_argument("--max-descendants", type=int, default=DEFAULT_MAX_DESCENDANTS)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-dir", type=Path, required=True)
    actions = parser.add_subparsers(dest="action", required=True)
    for name in ("run", "start"):
        action = actions.add_parser(name)
        serve.add_serve_options(action)
        _add_supervisor_options(action)
    actions.add_parser("status")
    stop = actions.add_parser("stop")
    stop.add_argument("--expect-pid", type=int, help="Refuse to act on a replacement server")
    stop.add_argument(
        "--if-idle",
        action="store_true",
        help="Require zero running, waiting and KV usage before stopping",
    )
    stop.add_argument("--timeout", type=float, default=DEFAULT_STOP_TIMEOUT)
    return parser


def _run_command(args, root: Path) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--state-dir",
        str(root),
        "run",
        str(args.model.resolve()),
        "--port",
        str(args.port),
        "--seqs",
        str(args.seqs),
        "--blocks",
        str(args.blocks),
        "--batch-tokens",
        str(args.batch_tokens),
        "--long-prefill-tokens",
        str(args.long_prefill_tokens),
        "--prefill-interval",
        str(args.prefill_interval),
        "--mtp" if args.mtp else "--no-mtp",
        *(["--kv-int8"] if args.kv_int8 else []),
        *(["--vision"] if args.vision else []),
        *(["--prefix-caching"] if args.prefix_caching else []),
        "--backoff-base",
        str(args.backoff_base),
        "--backoff-max",
        str(args.backoff_max),
        "--max-restarts",
        str(args.max_restarts),
        "--restart-window",
        str(args.restart_window),
        "--stable-seconds",
        str(args.stable_seconds),
        "--poll-interval",
        str(args.poll_interval),
        "--orphan-timeout",
        str(args.orphan_timeout),
        "--max-descendants",
        str(args.max_descendants),
    ]
    return command


def _start_detached(args, root: Path) -> int:
    with (root / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = _read_record(root / "supervisor.json")
        if record:
            existing = owned_supervisor(record)
            if existing is not None:
                raise SupervisorError(f"Supervisor already running: PID {existing.pid}")
        record = _read_record(root / "server.json")
        if record:
            try:
                existing = serve.owned_process(record)
            except Exception as error:
                raise SupervisorError(str(error)) from error
            if existing is not None:
                raise SupervisorError(f"Already running: PID {existing.pid}")
        child = subprocess.Popen(
            _run_command(args, root),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
        )
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if child.poll() is not None:
            raise SupervisorError("Supervisor exited before it recorded its PID")
        record = _read_record(root / "supervisor.json")
        if record.get("pid") == child.pid and owned_supervisor(record) is not None:
            print(f"Started supervisor PID {child.pid}; log: {root / 'supervisor.log'}", flush=True)
            return 0
        time.sleep(0.1)
    raise SupervisorError("Supervisor did not start; inspect supervisor.log")


def status(root: Path) -> int:
    try:
        supervisor_record = _read_record(root / "supervisor.json")
        supervisor_proc = owned_supervisor(supervisor_record) if supervisor_record else None
        supervisor_state = "not running"
        if supervisor_proc is not None:
            supervisor_state = f"running PID {supervisor_proc.pid}"
    except SupervisorError as error:
        supervisor_state = f"identity mismatch ({error})"
        supervisor_proc = None
    try:
        server_record = _read_record(root / "server.json")
        server_proc = serve.owned_process(server_record) if server_record else None
        server_state = "not running"
        if server_proc is not None:
            server_state = f"running PID {server_proc.pid}"
    except Exception as error:
        server_state = f"identity mismatch ({error})"
        server_proc = None
    print(f"supervisor: {supervisor_state}")
    print(f"server: {server_state}")
    print(f"log: {root / 'supervisor.log'}")
    return 0 if supervisor_proc is not None or server_proc is not None else 1


def stop_supervisor(
    root: Path,
    *,
    expect_pid: int | None = None,
    if_idle: bool = False,
    timeout: float = DEFAULT_STOP_TIMEOUT,
) -> int:
    with (root / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = _read_record(root / "supervisor.json")
        proc = owned_supervisor(record) if record else None
        if proc is None:
            raise SupervisorError("Supervisor not running")
        server_record = _read_record(root / "server.json")
        try:
            server_proc = serve.owned_process(server_record) if server_record else None
        except Exception as error:
            raise SupervisorError(str(error)) from error
        if expect_pid is not None and (server_proc is None or server_proc.pid != expect_pid):
            raise SupervisorError("Different server PID; check status before proceeding")
        if if_idle and server_proc is not None:
            try:
                stats = serve.snapshot(server_record)
            except Exception as error:
                raise SupervisorError("Cannot read server metrics; check the service before stopping") from error
            if not stats["idle"]:
                raise SupervisorError("Server is busy; stop new admissions and wait for it to drain")
        proc.terminate()
    try:
        _, remaining = psutil.wait_procs([proc], timeout=timeout)
    except psutil.TimeoutExpired:
        remaining = [proc]
    if remaining:
        raise SupervisorError(f"Supervisor still running after {timeout:g}s; inspect supervisor.log")
    # A detached supervisor is not our child, so its exit alone cannot tell
    # us whether it drained the server or exited after a stop failure.
    if server_record:
        try:
            live = serve.owned_process(server_record)
        except Exception as error:
            raise SupervisorError("Cannot verify the previous replica exited; inspect supervisor.log") from error
        if live is not None:
            raise SupervisorError("Server still running after supervisor exit; inspect supervisor.log")
    for entry in record.get("descendants", []):
        child, _ = _descendant_process(entry)
        if child is not None and child.name().startswith("VLLM::"):
            raise SupervisorError("Engine or worker still running after supervisor exit; inspect supervisor.log")
    return 0


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    os.umask(0o077)
    root = args.state_dir.resolve()
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = root.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        parser.error("Use a dedicated, owner-only state directory (mode 0700)")
    if args.action in ("run", "start"):
        try:
            serve.serve_args(serve_namespace(args))
        except (ValueError, OSError) as error:
            parser.error(str(error))
    if args.action == "run":
        supervisor = Supervisor(
            root,
            serve_namespace(args),
            backoff_base=args.backoff_base,
            backoff_max=args.backoff_max,
            max_restarts=args.max_restarts,
            restart_window=args.restart_window,
            stable_seconds=args.stable_seconds,
            poll_interval=args.poll_interval,
            orphan_timeout=args.orphan_timeout,
            max_descendants=args.max_descendants,
        )

        def _request_stop(signum, frame):
            supervisor.request_stop()

        signal.signal(signal.SIGTERM, _request_stop)
        signal.signal(signal.SIGINT, _request_stop)
        raise SystemExit(supervisor.run())
    log = SupervisorLog(root / "supervisor.log")
    try:
        if args.action == "start":
            raise SystemExit(_start_detached(args, root))
        if args.action == "status":
            raise SystemExit(status(root))
        if args.action == "stop":
            raise SystemExit(
                stop_supervisor(
                    root,
                    expect_pid=args.expect_pid,
                    if_idle=args.if_idle,
                    timeout=args.timeout,
                )
            )
    except SupervisorError as error:
        log.write("command_refused", detail=str(error))
        parser.error(str(error))


if __name__ == "__main__":
    main()
