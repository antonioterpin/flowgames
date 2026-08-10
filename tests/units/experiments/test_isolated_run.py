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
    monkeypatch.setattr(isolated_run, "kill_process_group", killed.append)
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
    monkeypatch.setattr(isolated_run, "kill_process_group", killed.append)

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
