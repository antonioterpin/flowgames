"""Central PID-file registry for every process FlowGames launches.

Clean exits need none of this: every entry point tears its children
down on Ctrl-C / ``SIGTERM``. The registry exists for the *abrupt*
exits that skip all Python cleanup -- ``kill -9``, the OOM killer, a
vendor-driver segfault, a dropped SSH session, power loss -- after
which the machine may still be running component processes that hold
the GPU, serial ports, or the CAN channel.

Mechanism:

- Whenever a process is launched (a top-level entry point registering
  itself, or a parent registering a child it spawned), a JSON record
  is written to the registry directory (``FLOWGAMES_PID_DIR``, default
  ``~/.cache/flowgames/pids``): pid, optional process-group id, a
  human-readable name, the command line, and the kernel *starttime* of
  the process.
- On confirmed exit the record is removed. A record that outlives its
  process is exactly the trace of an abrupt teardown.
- ``python -m flowgames.pids`` lists the records (``list``), drops the
  stale ones (``clean``), or reaps the survivors (``kill --yes``:
  SIGTERM, bounded wait, SIGKILL).

The recorded starttime is what makes reaping safe: PIDs are recycled,
so before any signal the current occupant of the pid is compared
against the recorded starttime, and a mismatch means the registered
process is already dead -- the record is dropped without signalling
anyone.

Safety class: software-only. The tool signals only processes recorded
in this registry and never commands hardware; after reaping, devices
may still be in their last commanded state (motors spinning, laser
armed) -- run the hardware recovery commands in
``docs/guides/manual-testing.md``.

This module deliberately uses ``print`` for its CLI output: it is the
recovery tool for the situations where the goggles logging host itself
may be among the casualties (see the logging rule in
``docs/standards/code-organization.md``).
"""

from __future__ import annotations

import argparse
import atexit
import contextlib
import json
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "PidRecord",
    "is_alive",
    "load_records",
    "main",
    "pid_dir",
    "reap",
    "register",
    "track_current_process",
    "unregister",
]

_DEFAULT_DIR = Path.home() / ".cache" / "flowgames" / "pids"
_REAP_POLL_S = 0.05
_KILL_CONFIRM_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class PidRecord:
    """One registered process, as persisted in its PID file.

    Attributes:
        pid: Process id at registration time.
        pgid: Process-group id, when the process leads (or belongs to) a
            group that should be reaped as a whole; ``None`` otherwise.
        kill_group: Whether reaping should signal the whole group
            (``pgid``) instead of just ``pid``.
        name: Human-readable label (entry point or component name).
        cmdline: The process's command line at registration time.
        starttime: Kernel starttime (clock ticks since boot) of the
            process at registration; the PID-reuse guard.
        created: Unix timestamp of the registration.
        path: The record's file, so it can be removed after a reap.
    """

    pid: int
    pgid: int | None
    kill_group: bool
    name: str
    cmdline: str
    starttime: int | None
    created: float
    path: Path


def pid_dir() -> Path:
    """Return the registry directory (``FLOWGAMES_PID_DIR`` overrides)."""
    override = os.environ.get("FLOWGAMES_PID_DIR")
    return Path(override) if override else _DEFAULT_DIR


def _proc_stat(pid: int) -> tuple[str, int] | None:
    """Return ``(state, starttime)`` of ``pid``, or ``None`` if gone.

    The starttime (clock ticks since boot, field 22 of
    ``/proc/<pid>/stat``) uniquely identifies a live process together
    with its pid: a recycled pid gets a new starttime, so a recorded
    (pid, starttime) pair can never match a different process. The
    state character distinguishes a running process from a zombie: a
    dead child whose parent has not ``wait()``ed it yet keeps its
    ``/proc`` entry (state ``Z``) but needs no signal.

    Args:
        pid: Process id to look up.

    Returns:
        The state character and starttime, or ``None`` when the process
        does not exist (or ``/proc`` is unreadable for it).
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        # The comm field may contain spaces and parentheses; everything
        # after the LAST ')' is whitespace-separated, starting at field 3
        # ("state"), which puts starttime (field 22) at index 19.
        fields = stat.rsplit(")", 1)[1].split()
        return fields[0], int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _proc_starttime(pid: int) -> int | None:
    """Return the starttime of a non-zombie ``pid``, or ``None`` if gone.

    Args:
        pid: Process id to look up.

    Returns:
        The starttime in clock ticks, or ``None`` when the process does
        not exist, is unreadable, or is a zombie (dead, not yet reaped
        by its parent -- it needs no signal and holds no resources).
    """
    stat = _proc_stat(pid)
    if stat is None or stat[0] in ("Z", "X"):
        return None
    return stat[1]


def _proc_cmdline(pid: int) -> str:
    """Return the command line of ``pid`` (best effort, for humans)."""
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode(errors="replace").strip()
    except OSError:
        return ""


def _record_path(pid: int) -> Path:
    """Return the registry file for ``pid``."""
    return pid_dir() / f"{pid}.json"


def register(
    name: str,
    pid: int | None = None,
    *,
    pgid: int | None = None,
    kill_group: bool = False,
) -> Path:
    """Record a launched process in the registry.

    Call this right after spawning a child (parent-side) or at the top
    of an entry point (self-registration). Pair with :func:`unregister`
    on confirmed exit; a record left behind is the trace the cleanup
    CLI recovers from.

    Args:
        name: Human-readable label for the process.
        pid: The process to record; defaults to the current process.
        pgid: Process-group id to record, for group reaping.
        kill_group: Whether reaping should signal the whole ``pgid``.

    Returns:
        The path of the written record.
    """
    pid = os.getpid() if pid is None else pid
    directory = pid_dir()
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "pid": pid,
        "pgid": pgid,
        "kill_group": kill_group,
        "name": name,
        "cmdline": _proc_cmdline(pid),
        "starttime": _proc_starttime(pid),
        "created": time.time(),
    }
    path = _record_path(pid)
    # Atomic replace: a crash mid-write must not leave a truncated record
    # in place of a good one.
    tmp_path = directory / f".{pid}.json.tmp"
    tmp_path.write_text(json.dumps(record))
    tmp_path.replace(path)
    return path


def unregister(pid: int | None = None) -> None:
    """Remove a process's record (idempotent).

    Args:
        pid: The recorded process; defaults to the current process.
    """
    pid = os.getpid() if pid is None else pid
    _record_path(pid).unlink(missing_ok=True)


def track_current_process(name: str) -> None:
    """Register the current process and unregister it on clean exit.

    The atexit unregister runs on every *clean* exit -- normal return,
    unhandled exception, Ctrl-C -- so a record that survives this
    process is precisely the trace of an abrupt one (``kill -9``, OOM,
    segfault, power loss).

    A process that leads its own group (an isolated dispatcher child,
    a terminal foreground job) is recorded with ``kill_group``: its
    descendants share the pgid, so reaping the group catches whatever
    it spawned. This also keeps a child's self-registration from
    downgrading the group record its dispatcher already wrote for the
    same pid.

    Args:
        name: Human-readable label for this entry point.
    """
    pid = os.getpid()
    pgid = os.getpgid(pid)
    register(name, pid=pid, pgid=pgid, kill_group=pgid == pid)
    atexit.register(unregister, pid)


def load_records() -> list[PidRecord]:
    """Return every readable record in the registry, sorted by pid.

    Corrupt files (e.g. from a crash mid-write on a non-atomic
    filesystem) are skipped, not fatal: the cleanup tool must keep
    working with whatever survived.
    """
    directory = pid_dir()
    if not directory.is_dir():
        return []
    records: list[PidRecord] = []
    for path in sorted(directory.glob("*.json")):
        try:
            raw = json.loads(path.read_text())
            records.append(
                PidRecord(
                    pid=int(raw["pid"]),
                    pgid=raw.get("pgid"),
                    kill_group=bool(raw.get("kill_group", False)),
                    name=str(raw.get("name", "?")),
                    cmdline=str(raw.get("cmdline", "")),
                    starttime=raw.get("starttime"),
                    created=float(raw.get("created", 0.0)),
                    path=path,
                )
            )
        except (OSError, ValueError, KeyError, TypeError):
            print(f"[flowgames.pids] skipping unreadable record: {path}")
    return records


def is_alive(record: PidRecord) -> bool:
    """Whether the *registered* process (not a recycled pid) is alive.

    Args:
        record: The registry entry to check.

    Returns:
        ``True`` only when a process with the recorded pid exists AND
        its kernel starttime matches the recorded one.
    """
    current = _proc_starttime(record.pid)
    return current is not None and current == record.starttime


def reap(record: PidRecord, *, term_timeout_s: float = 10.0) -> str:
    """Terminate a registered process (or group) and drop its record.

    SIGTERM first -- that runs the target's own teardown (motors
    zeroed, laser disabled) -- then SIGKILL after a bounded wait. The
    starttime guard runs immediately before signalling, so a recycled
    pid is never signalled.

    Args:
        record: The registry entry to reap.
        term_timeout_s: How long to wait for SIGTERM to work before
            escalating to SIGKILL.

    Returns:
        One of ``"gone"`` (already dead; record dropped),
        ``"skipped"`` (refused: the record points at this very process
        or an invalid pid), ``"terminated"`` (SIGTERM sufficed), or
        ``"killed"`` (escalated to SIGKILL).
    """
    if not is_alive(record):
        record.path.unlink(missing_ok=True)
        return "gone"
    if record.pid <= 1 or record.pid == os.getpid():
        return "skipped"

    _signal_record(record, signal.SIGTERM)
    if _wait_dead(record, timeout_s=term_timeout_s):
        record.path.unlink(missing_ok=True)
        return "terminated"

    _signal_record(record, signal.SIGKILL)
    _wait_dead(record, timeout_s=_KILL_CONFIRM_TIMEOUT_S)
    record.path.unlink(missing_ok=True)
    return "killed"


def _signal_record(record: PidRecord, signum: int) -> None:
    """Deliver ``signum`` to the record's process or group (best effort)."""
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        if record.kill_group and record.pgid:
            os.killpg(record.pgid, signum)
        else:
            os.kill(record.pid, signum)


def _wait_dead(record: PidRecord, *, timeout_s: float) -> bool:
    """Poll until the registered process is gone or the timeout expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not is_alive(record):
            return True
        time.sleep(_REAP_POLL_S)
    return not is_alive(record)


def _describe(record: PidRecord) -> str:
    """One human-readable listing line for a record."""
    state = "LIVE " if is_alive(record) else "stale"
    group = f" pgid={record.pgid}" if record.kill_group else ""
    cmd = f" :: {record.cmdline}" if record.cmdline else ""
    return f"{state} pid={record.pid}{group} {record.name}{cmd}"


def main(argv: list[str] | None = None) -> int:
    """CLI: list, clean, or kill the registered processes.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code (0 on success).
    """
    parser = argparse.ArgumentParser(
        prog="python -m flowgames.pids",
        description=(
            "Recover from an abrupt teardown: list the processes "
            "FlowGames launched and never confirmed dead, then clean the "
            "stale records or kill the survivors. Software-only -- after "
            "a kill, put the hardware back in a safe state (see "
            "docs/guides/manual-testing.md)."
        ),
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list", help="Show every record (default).")
    sub.add_parser("clean", help="Drop records of dead processes.")
    p_kill = sub.add_parser(
        "kill", help="SIGTERM (then SIGKILL) every live record."
    )
    p_kill.add_argument(
        "--yes",
        action="store_true",
        help="Actually signal; without it, only show what would be killed.",
    )
    p_kill.add_argument(
        "--term-timeout",
        type=float,
        default=10.0,
        help="Seconds to wait on SIGTERM before SIGKILL (default: 10).",
    )
    args = parser.parse_args(argv)

    records = load_records()
    command = args.command or "list"

    if command == "list":
        if not records:
            print(f"registry empty ({pid_dir()})")
        for record in records:
            print(_describe(record))
        return 0

    if command == "clean":
        for record in records:
            if not is_alive(record):
                record.path.unlink(missing_ok=True)
                print(f"cleaned {_describe(record)}")
        return 0

    # kill
    live = [r for r in records if is_alive(r)]
    for record in records:
        if record not in live:
            record.path.unlink(missing_ok=True)
            print(f"cleaned {_describe(record)}")
    if not live:
        print("nothing to kill")
        return 0
    if not args.yes:
        for record in live:
            print(f"would kill {_describe(record)}")
        print("re-run with --yes to signal these processes")
        return 0
    for record in live:
        outcome = reap(record, term_timeout_s=args.term_timeout)
        print(f"{outcome} {_describe(record)}")
    print(
        "reminder: reaping is software-only -- if motors or the laser were "
        "live, run the hardware recovery commands in "
        "docs/guides/manual-testing.md."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
