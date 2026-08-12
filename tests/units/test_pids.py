"""Tests for the central PID-file registry (``flowgames.pids``).

The registry is what makes an *abrupt* teardown recoverable: every
process FlowGames launches leaves a PID file behind until its exit is
confirmed, so ``python -m flowgames.pids`` can find and reap survivors
after a `kill -9`, an OOM kill, or a dropped SSH session. These tests
pin the record contents, the PID-reuse guard (a recycled PID must never
be signalled), and the reap semantics for single processes and whole
process groups.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from flowgames import pids


@pytest.fixture(autouse=True)
def _isolated_pid_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the registry at a per-test directory."""
    pid_dir = tmp_path / "pids"
    monkeypatch.setenv("FLOWGAMES_PID_DIR", str(pid_dir))
    return pid_dir


@pytest.fixture
def sleeper() -> Iterator[subprocess.Popen[bytes]]:
    """A disposable child process the tests can register and reap."""
    proc = subprocess.Popen(
        [
            "sleep",
            "60",
        ]
    )
    yield proc
    if proc.poll() is None:
        proc.kill()
    proc.wait()


def test_register_writes_a_reuse_guarded_record() -> None:
    """The record carries the identity needed to survive PID reuse."""
    path = pids.register("unit-test", pid=os.getpid())

    record = json.loads(path.read_text())
    assert record["pid"] == os.getpid(), "the record must carry the pid"
    assert record["name"] == "unit-test", "the record must carry the name"
    assert record["starttime"] == pids._proc_starttime(os.getpid()), (
        "the record must pin the /proc starttime so a recycled pid is "
        "never mistaken for the registered process"
    )
    assert (
        "python" in record["cmdline"]
    ), "the record must carry the cmdline for human inspection"

    entry = pids.load_records()[0]
    assert pids.is_alive(entry), "a live, matching process must be alive"

    pids.unregister(os.getpid())
    assert not pids.load_records(), "unregister must remove the record"
    pids.unregister(os.getpid())  # idempotent: a second call must not raise


def test_recycled_pid_is_stale_and_never_signalled() -> None:
    """A record whose starttime mismatches must be treated as dead."""
    path = pids.register("stale", pid=os.getpid())
    record = json.loads(path.read_text())
    record["starttime"] = record["starttime"] - 12345
    path.write_text(json.dumps(record))

    entry = pids.load_records()[0]
    assert not pids.is_alive(
        entry
    ), "a starttime mismatch means the pid was recycled; the entry is stale"

    # Reaping the stale entry must remove the file WITHOUT signalling the
    # current occupant of the pid (this test process).
    outcome = pids.reap(entry)
    assert outcome == "gone", "a stale entry reaps to 'gone'"
    assert not pids.load_records(), "reap must remove the stale record"


def test_reap_terminates_a_live_child(
    sleeper: subprocess.Popen[bytes],
) -> None:
    """Reap sends SIGTERM and confirms the child is gone."""
    pids.register("sleeper", pid=sleeper.pid)
    entry = pids.load_records()[0]
    assert pids.is_alive(entry), "the child must be alive before the reap"

    outcome = pids.reap(entry, term_timeout_s=5.0)

    assert outcome == "terminated", "SIGTERM must suffice for a sleeper"
    assert sleeper.wait(timeout=5) != 0, "the child must be dead"
    assert not pids.load_records(), "reap must remove the record"


def test_reap_escalates_to_sigkill(tmp_path: Path) -> None:
    """A child that ignores SIGTERM is SIGKILLed after the bounded wait."""
    script = tmp_path / "ignore_term.py"
    script.write_text(
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.PIPE
    )
    try:
        assert proc.stdout is not None, "the child must pipe stdout"
        assert proc.stdout.readline().strip() == b"ready", (
            "the child must have installed its SIGTERM ignore before "
            "the reap races it"
        )
        pids.register("stubborn", pid=proc.pid)
        entry = pids.load_records()[0]

        outcome = pids.reap(entry, term_timeout_s=0.3)

        assert outcome == "killed", "an ignored SIGTERM must escalate"
        assert (
            proc.wait(timeout=5) == -signal.SIGKILL
        ), "the child must die by SIGKILL"
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def test_reap_kills_a_whole_process_group(tmp_path: Path) -> None:
    """A group entry takes down the leader's descendants too."""
    script = tmp_path / "leader.py"
    script.write_text(
        "import subprocess, sys, time\n"
        "child = subprocess.Popen(['sleep', '60'])\n"
        "print(child.pid, flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None, "the leader must pipe stdout"
        grandchild_pid = int(proc.stdout.readline())
        pids.register(
            "group", pid=proc.pid, pgid=os.getpgid(proc.pid), kill_group=True
        )
        entry = pids.load_records()[0]

        outcome = pids.reap(entry, term_timeout_s=5.0)

        assert outcome == "terminated", "SIGTERM must reach the group"
        assert proc.wait(timeout=5) is not None, "the leader must be dead"
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pids._proc_starttime(grandchild_pid) is None:
                break
            time.sleep(0.05)
        assert (
            pids._proc_starttime(grandchild_pid) is None
        ), "the grandchild must die with its group"
    finally:
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()


def test_track_current_process_registers_and_cleans_on_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Self-tracking registers now and unregisters via atexit."""
    callbacks: list[tuple] = []
    monkeypatch.setattr(
        pids.atexit,
        "register",
        lambda fn, *args: callbacks.append((fn, args)),
    )

    pids.track_current_process("self-test")

    records = pids.load_records()
    assert [r.name for r in records] == [
        "self-test"
    ], "tracking must register the current process immediately"
    assert callbacks, "tracking must arm an atexit unregister"
    for fn, args in callbacks:
        fn(*args)
    assert (
        not pids.load_records()
    ), "the atexit callback must remove the record on clean exit"


def test_corrupt_record_is_surfaced_not_fatal() -> None:
    """A truncated record (crash mid-write) must not break the listing."""
    pids.pid_dir().mkdir(parents=True, exist_ok=True)
    (pids.pid_dir() / "999999.json").write_text("{not json")
    pids.register("good", pid=os.getpid())

    records = pids.load_records()

    assert [r.name for r in records] == [
        "good"
    ], "the corrupt record must be skipped, the good one kept"


def test_cli_list_clean_and_kill(
    sleeper: subprocess.Popen[bytes],
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI lists entries, cleans stale ones, and kills live ones."""
    # One live entry, one stale entry (wrong starttime -> recycled pid).
    pids.register("live-child", pid=sleeper.pid)
    stale_path = pids.register("stale-child", pid=os.getpid())
    record = json.loads(stale_path.read_text())
    record["starttime"] -= 1
    stale_path.write_text(json.dumps(record))

    assert pids.main(["list"]) == 0, "list must succeed"
    out = capsys.readouterr().out
    assert "live-child" in out, "list must show the live record"
    assert "stale-child" in out, "list must show the stale record"

    assert pids.main(["clean"]) == 0, "clean must succeed"
    names = {r.name for r in pids.load_records()}
    assert names == {"live-child"}, "clean removes only stale records"

    assert pids.main(["kill", "--yes"]) == 0, "kill must succeed"
    assert sleeper.wait(timeout=5) != 0, "kill must reap the live child"
    assert not pids.load_records(), "kill leaves an empty registry"
