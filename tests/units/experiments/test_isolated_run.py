"""Tests for the shared isolated-run helpers.

A Hydra job hands its resolved config to a child that runs in its own session,
so the dispatcher owns two things the child cannot do for itself: giving the
job a runtime endpoint that the kernel will actually accept, and passing a
termination signal down to the component tree.
"""

from __future__ import annotations

import io
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.shared import isolated_run

_LONG_BASE = (
    "/tmp/" + "/".join(["a-directory-with-a-long-name"] * 3) + "/gg.sock"
)


def test_job_socket_stays_next_to_a_short_base(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job's socket is the caller's, suffixed, when that path fits."""
    monkeypatch.setenv("GOGGLES_SOCKET", "/tmp/gg.sock")

    socket_path = isolated_run.isolated_runtime_env(port_env_vars=())[
        "GOGGLES_SOCKET"
    ]

    assert socket_path.startswith(
        "/tmp/gg.sock."
    ), f"a short base socket must carry the job suffix, got {socket_path}"


def test_job_socket_of_a_deep_base_still_binds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A base too deep to suffix falls back to the runtime directory."""
    monkeypatch.setenv("GOGGLES_SOCKET", _LONG_BASE)
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))

    socket_path = isolated_run.isolated_runtime_env(port_env_vars=())[
        "GOGGLES_SOCKET"
    ]

    assert len(os.fsencode(socket_path)) <= isolated_run._SOCKET_PATH_MAX, (
        "a job socket must fit the kernel's sun_path, got "
        f"{len(os.fsencode(socket_path))} bytes"
    )
    assert socket_path.startswith(
        str(tmp_path)
    ), f"the fallback socket must live in the runtime dir, got {socket_path}"


class _FakeChild:
    """A child whose first wait is interrupted by a SIGTERM to this process."""

    def __init__(self) -> None:
        """Start with the pipes the runner drains and no completed waits."""
        self.pid = os.getpid()
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")
        self.waits = 0

    def wait(self, timeout: float | None = None) -> int:
        """Signal this process on the first call, then report a clean exit.

        Args:
            timeout: Accepted for the Popen interface; unused.

        Returns:
            The child's exit status.
        """
        self.waits += 1
        if self.waits == 1:
            assert (
                signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
            ), "the runner must install its handler before waiting"
            os.kill(os.getpid(), signal.SIGTERM)
        return 0


def test_sigterm_tears_down_the_isolated_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminating the dispatcher stops the child instead of orphaning it."""
    child = _FakeChild()
    killed: list[object] = []
    monkeypatch.setattr(
        isolated_run.subprocess, "Popen", lambda *_a, **_k: child
    )
    monkeypatch.setattr(
        isolated_run,
        "kill_process_group",
        lambda proc, **_kw: killed.append(proc),
    )
    previous = signal.getsignal(signal.SIGTERM)

    with pytest.raises(SystemExit) as exit_info:
        isolated_run.run_resolved_config(
            OmegaConf.create({"a": 1}),
            run_one_module="tests.support.missing",
            port_env_vars=(),
            temp_prefix="isolated_run_test_",
        )

    assert killed == [
        child
    ], "the child's process group must be torn down on SIGTERM"
    assert exit_info.value.code == 128 + int(
        signal.SIGTERM
    ), f"the dispatcher must exit as terminated, got {exit_info.value.code}"
    assert (
        signal.getsignal(signal.SIGTERM) is previous
    ), "the runner must restore the handler it replaced"


def test_child_output_is_relayed_live(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each line reaches the console as it is read, not as an exit dump.

    The demo is interactive, so its nodes' logs must stream while it
    runs; a pipe that only empties at exit reads as a silent console.
    """
    chunks: list[str] = []

    isolated_run._drain_pipe(
        io.StringIO("ready\nstreaming\n"), chunks, sys.stdout
    )

    assert (
        capsys.readouterr().out == "ready\nstreaming\n"
    ), "the child's lines must be relayed to the console"
    assert chunks == [
        "ready\n",
        "streaming\n",
    ], "the lines must also accumulate for a failing child's error"


class _InterruptedChild(_FakeChild):
    """A child whose first wait is interrupted by Ctrl-C."""

    def wait(self, timeout: float | None = None) -> int:
        """Raise KeyboardInterrupt once, then report a clean exit.

        Args:
            timeout: Accepted for the Popen interface; unused.

        Returns:
            The child's exit status.
        """
        self.waits += 1
        if self.waits == 1:
            raise KeyboardInterrupt
        return 0


def test_ctrl_c_stops_the_demo_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Ctrl-C tears the child down and exits as interrupted, quietly.

    Ctrl-C is the demo's documented stop, so it must not surface as a
    KeyboardInterrupt traceback from the dispatcher.
    """
    child = _InterruptedChild()
    killed: list[object] = []
    monkeypatch.setattr(
        isolated_run.subprocess, "Popen", lambda *_a, **_k: child
    )
    monkeypatch.setattr(
        isolated_run,
        "kill_process_group",
        lambda proc, **_kw: killed.append(proc),
    )

    with pytest.raises(SystemExit) as exit_info:
        isolated_run.run_resolved_config(
            OmegaConf.create({"a": 1}),
            run_one_module="tests.support.missing",
            port_env_vars=(),
            temp_prefix="isolated_run_test_",
        )

    assert killed == [
        child
    ], "the child's process group must be torn down on Ctrl-C"
    assert exit_info.value.code == 128 + int(
        signal.SIGINT
    ), f"the dispatcher must exit as interrupted, got {exit_info.value.code}"
    assert (
        "[isolated run] stopped" in capsys.readouterr().out
    ), "the stop must be announced instead of a traceback"


class _TimingOutChild(_FakeChild):
    """A child whose bounded wait times out, then reports a signal death."""

    def wait(self, timeout: float | None = None) -> int:
        """Time out the first (bounded) wait, then report SIGKILLed.

        Args:
            timeout: The bound the runner waits under; the first bounded
                call times out.

        Returns:
            The child's exit status after the group kill.
        """
        self.waits += 1
        if self.waits == 1 and timeout is not None:
            raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout)
        self.returncode = -int(signal.SIGKILL)
        return self.returncode


class _ExitingChild(_FakeChild):
    """A child that exits on its own with a configured status."""

    def __init__(self, returncode: int, stdout: str = "") -> None:
        """Configure the exit status and canned output.

        Args:
            returncode: Exit status every wait reports.
            stdout: Canned standard output the pipe relay drains.
        """
        super().__init__()
        self.returncode = returncode
        self.stdout = io.StringIO(stdout)

    def wait(self, timeout: float | None = None) -> int:
        """Report the configured exit immediately.

        Args:
            timeout: Accepted for the Popen interface; unused.

        Returns:
            The configured exit status.
        """
        self.waits += 1
        return self.returncode


def test_timeout_kills_the_group_and_reports_without_raising(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With check=False a hung child is killed and reported, not raised."""
    child = _TimingOutChild()
    killed: list[object] = []
    monkeypatch.setattr(
        isolated_run.subprocess, "Popen", lambda *_a, **_k: child
    )
    monkeypatch.setattr(
        isolated_run,
        "kill_process_group",
        lambda proc, **_kw: killed.append(proc),
    )

    result = isolated_run.run_resolved_config(
        OmegaConf.create({"a": 1}),
        run_one_module="tests.support.missing",
        temp_prefix="isolated_run_test_",
        timeout_s=0.01,
        check=False,
    )

    assert killed == [child], "a hung child's group must be killed"
    assert result.timed_out, "the result must report the timeout"
    assert result.returncode == -int(
        signal.SIGKILL
    ), "the result must carry the post-kill exit status"


def test_timeout_raises_under_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With check (the strict default) a timeout raises TimeoutExpired."""
    child = _TimingOutChild()
    monkeypatch.setattr(
        isolated_run.subprocess, "Popen", lambda *_a, **_k: child
    )
    monkeypatch.setattr(
        isolated_run, "kill_process_group", lambda proc, **_kw: None
    )

    with pytest.raises(subprocess.TimeoutExpired):
        isolated_run.run_resolved_config(
            OmegaConf.create({"a": 1}),
            run_one_module="tests.support.missing",
            temp_prefix="isolated_run_test_",
            timeout_s=0.01,
        )


def test_failed_child_returns_result_with_output_when_not_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """check=False hands back the exit status and captured output.

    Batch dispatchers (the open-loop sweep) parse the child's stdout
    for a scores marker and must keep going past a failed point, so the
    failure comes back as data -- with the group still swept, because a
    crashed leader can leave nodes it spawned running in its group.
    """
    child = _ExitingChild(returncode=3, stdout="marker line\n")
    killed: list[object] = []
    monkeypatch.setattr(
        isolated_run.subprocess, "Popen", lambda *_a, **_k: child
    )
    monkeypatch.setattr(
        isolated_run,
        "kill_process_group",
        lambda proc, **_kw: killed.append(proc),
    )

    result = isolated_run.run_resolved_config(
        OmegaConf.create({"a": 1}),
        run_one_module="tests.support.missing",
        temp_prefix="isolated_run_test_",
        check=False,
    )

    assert result.returncode == 3, "the exit status must come back as data"
    assert not result.timed_out, "a plain failure is not a timeout"
    assert (
        result.stdout == "marker line\n"
    ), "the child's stdout must be captured for the caller"
    assert killed == [child], "the crashed child's group must be swept"


def test_caller_env_is_used_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An explicit env reaches the child untouched (no re-isolation)."""
    child = _ExitingChild(returncode=0)
    captured: dict[str, object] = {}

    def _capture_popen(*args: object, **kwargs: object) -> _ExitingChild:
        captured.update(kwargs)
        return child

    monkeypatch.setattr(isolated_run.subprocess, "Popen", _capture_popen)

    isolated_run.run_resolved_config(
        OmegaConf.create({"a": 1}),
        run_one_module="tests.support.missing",
        temp_prefix="isolated_run_test_",
        env={"ONLY_THIS": "1"},
        check=False,
    )

    assert captured["env"] == {"ONLY_THIS": "1"}, (
        "a caller-built env (the evaluator's per-trial ports and socket) "
        "must be used verbatim"
    )


def test_kill_process_group_escalates_after_the_grace(
    tmp_path: Path,
) -> None:
    """A group that ignores SIGTERM is SIGKILLed once the grace expires."""
    script = tmp_path / "ignore_term.py"
    script.write_text(
        "import signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "print('ready', flush=True)\n"
        "time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None, "the child must pipe stdout"
        assert proc.stdout.readline().strip() == "ready", (
            "the child must have installed its SIGTERM ignore before "
            "the kill races it"
        )

        isolated_run.kill_process_group(proc, grace_s=0.3)

        assert proc.wait(timeout=5) == -int(
            signal.SIGKILL
        ), "the group must die by SIGKILL after the grace"
    finally:
        if proc.poll() is None:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        proc.wait()
