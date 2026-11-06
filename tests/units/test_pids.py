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
    kill = os.kill
    yield proc
    if proc.poll() is None:
        kill(proc.pid, signal.SIGKILL)
    proc.wait(timeout=5)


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
    assert path.exists(), "A live process must retain its recovery record"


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


@pytest.mark.parametrize("group_alive", [False, True, None])
def test_track_current_process_registers_and_cleans_on_exit(
    monkeypatch: pytest.MonkeyPatch, group_alive: bool | None
) -> None:
    """Clean exit removes a record only when no group members remain."""
    monkeypatch.setattr(pids.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(
        pids, "_group_alive", lambda pgid, **kwargs: group_alive
    )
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
    assert bool(pids.load_records()) is (
        group_alive is not False
    ), "Remove a cleanly exited group; retain surviving or uncertain groups"


def test_corrupt_record_is_surfaced_not_fatal(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A truncated record (crash mid-write) must not break the listing."""
    pids.pid_dir().mkdir(parents=True, exist_ok=True)
    (pids.pid_dir() / "999999.json").write_text("{not json")
    pids.register("good", pid=os.getpid())

    records = pids.load_records()

    assert [r.name for r in records] == [
        "good"
    ], "the corrupt record must be skipped, the good one kept"
    captured = capsys.readouterr()
    assert (
        "skipping unreadable record" in captured.err
    ), "Report corrupt records"
    assert not captured.out, "Recovery diagnostics belong on stderr"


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


def test_failed_signal_preserves_the_record_and_reports_failure(
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed kill must stay recoverable and return a failing CLI status."""
    path = pids.register("cannot-kill", pid=sleeper.pid)
    monkeypatch.setattr(pids, "_KILL_CONFIRM_TIMEOUT_S", 0.01)

    def refuse(*args) -> None:
        raise PermissionError("not permitted")

    monkeypatch.setattr(pids.os, "kill", refuse)
    outcome = pids.reap(pids.load_records()[0], term_timeout_s=0.01)
    assert (
        outcome == "failed"
    ), "A refused signal is not a confirmed termination"
    assert path.exists(), "A failed kill must retain its recovery record"
    assert (
        pids.main(["kill", "--yes", "--term-timeout", "0"]) == 1
    ), "The recovery CLI must report cleanup failure"
    assert path.exists(), "The failed CLI attempt must leave the record usable"


def test_unconfirmed_sigkill_preserves_the_record(
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sending SIGKILL does not prove the process has exited."""
    path = pids.register("not-confirmed", pid=sleeper.pid)
    monkeypatch.setattr(pids.os, "kill", lambda *args: None)
    monkeypatch.setattr(pids, "_KILL_CONFIRM_TIMEOUT_S", 0)
    outcome = pids.reap(pids.load_records()[0], term_timeout_s=0)
    assert (
        outcome == "failed"
    ), "An unconfirmed SIGKILL must be reported as failed"
    assert path.exists(), "The record survives until exit is actually confirmed"


@pytest.fixture
def orphaned_group(
    tmp_path: Path,
) -> Iterator[tuple[subprocess.Popen[bytes], int, Path]]:
    """A disposable group whose leader exits before its stubborn child."""
    script = tmp_path / "group.py"
    release = tmp_path / "release"
    script.write_text(
        "import pathlib, subprocess, sys, time\n"
        "from flowgames import pids\n"
        "pids.track_current_process('orphaned-group')\n"
        "child = subprocess.Popen([sys.executable, '-c', "
        '"import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
        "print('ready', flush=True); time.sleep(60)\"], "
        "stdout=subprocess.PIPE)\n"
        "child.stdout.readline()\n"
        "print(child.pid, flush=True)\n"
        "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
    )
    leader = subprocess.Popen(
        [sys.executable, str(script), str(release)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    child_pid = None
    try:
        assert (
            leader.stdout is not None
        ), "The fixture must expose its child PID"
        child_pid = int(leader.stdout.readline())
        path = pids.register(
            "orphaned-group", pid=leader.pid, pgid=leader.pid, kill_group=True
        )
        release.touch()
        leader.wait(timeout=5)
        yield leader, child_pid, path
    finally:
        try:
            os.killpg(leader.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        leader.wait(timeout=5)


def test_dead_leader_does_not_make_its_live_group_stale(
    orphaned_group: tuple[subprocess.Popen[bytes], int, Path],
) -> None:
    """Unregister and clean must keep a group while descendants survive."""
    leader, child_pid, path = orphaned_group
    entry = pids.load_records()[0]
    assert pids.is_alive(entry), "A surviving child keeps the group record live"
    pids.unregister(leader.pid)
    assert path.exists(), "Unregister must check the whole recorded group"
    pids.main(["clean"])
    assert path.exists(), "Clean must preserve the leaderless group's trace"
    assert (
        pids._proc_starttime(child_pid) is not None
    ), "The fixture child must still be alive"


def test_reap_escalates_for_a_surviving_descendant(
    orphaned_group: tuple[subprocess.Popen[bytes], int, Path],
) -> None:
    """Reaping must wait for surviving descendants of an exited leader."""
    _, child_pid, path = orphaned_group
    outcome = pids.reap(pids.load_records()[0], term_timeout_s=0.05)
    assert (
        outcome == "killed"
    ), "The surviving SIGTERM-ignoring child needs SIGKILL"
    assert (
        pids._proc_starttime(child_pid) is None
    ), "The child must exit before dropping the group record"
    assert (
        not path.exists()
    ), "Confirmed whole-group termination permits removal"


def test_unreadable_process_is_not_treated_as_confirmed_dead(
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A procfs access error must retain the record and prevent signalling."""
    path = pids.register("unreadable", pid=sleeper.pid)
    original = Path.read_text
    sent = []

    def read_text(self: Path, *args, **kwargs):
        if str(self) == f"/proc/{sleeper.pid}/stat":
            raise PermissionError("unreadable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(pids.os, "kill", lambda *args: sent.append(args))
    pids.unregister(sleeper.pid)
    assert path.exists(), "Unreadable process state is not proof of exit"
    pids.main(["clean"])
    assert path.exists(), "Clean must retain uncertain records"
    outcome = pids.reap(pids.load_records()[0], term_timeout_s=0)
    assert outcome == "failed", "An unverifiable identity must not be signalled"
    assert not sent, "The PID-reuse guard must not be bypassed on read errors"


@pytest.mark.parametrize("error", [PermissionError, ValueError])
def test_unverifiable_group_preserves_its_record(
    orphaned_group: tuple[subprocess.Popen[bytes], int, Path],
    monkeypatch: pytest.MonkeyPatch,
    error: type[Exception],
) -> None:
    """An inaccessible or malformed descendant stat cannot prove group exit."""
    leader, child_pid, path = orphaned_group
    read = Path.read_text

    def read_stat(self: Path, *args, **kwargs):
        if str(self) == f"/proc/{child_pid}/stat":
            raise error("cannot inspect descendant")
        return read(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_stat)
    assert not pids.unregister(
        leader.pid
    ), "Unknown descendants must retain the group record"
    assert (
        pids.reap(pids.load_records()[0], term_timeout_s=0) == "failed"
    ), "Unverifiable groups must not be reported as terminated"
    assert path.exists(), "The group remains recoverable after inspection fails"


def test_reaper_refuses_its_own_process_group(
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A different recorded PID must not kill the reaper's own group."""
    path = pids.register(
        "same-group", pid=sleeper.pid, pgid=os.getpgrp(), kill_group=True
    )
    signals = []
    monkeypatch.setattr(
        pids.os, "killpg", lambda pgid, sig: signals.append(sig)
    )
    assert (
        pids.reap(pids.load_records()[0], term_timeout_s=0) == "skipped"
    ), "The caller's own group must be protected"
    assert not any(signals), "Only existence probes may target our own group"
    assert path.exists(), "Refused cleanup keeps the record"


def test_group_pid_reuse_never_signals_the_new_occupant(
    sleeper: subprocess.Popen[bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check leader identity before inspecting or killing groups."""
    path = pids.register(
        "recycled-group", pid=sleeper.pid, pgid=sleeper.pid, kill_group=True
    )
    raw = json.loads(path.read_text())
    raw["starttime"] -= 1
    path.write_text(json.dumps(raw))
    signals = []
    monkeypatch.setattr(pids.os, "killpg", lambda *args: signals.append(args))
    assert (
        pids.reap(pids.load_records()[0]) == "gone"
    ), "A reused leader PID makes its old record stale"
    assert (
        not signals
    ), "A different process identity must never receive a signal"
    assert not path.exists(), "The stale record can be removed"
