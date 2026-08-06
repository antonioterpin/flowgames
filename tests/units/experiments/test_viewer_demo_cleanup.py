"""Focused tests for env process-tree cleanup (shared assembly)."""

from __future__ import annotations

import psutil
import pytest

from flowgames.environment import assemble


def test_sigkill_tree_handles_process_access_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Return safely when Process lookup cannot produce a valid handle."""

    def deny_access(pid: int) -> psutil.Process:
        raise psutil.AccessDenied(pid=pid)

    monkeypatch.setattr(assemble.psutil, "Process", deny_access)

    assemble._sigkill_tree(1234, "vision", tag="viewer_demo")

    assert (
        "accessing process 'vision' failed" in capsys.readouterr().out
    ), "A process lookup failure must be reported, not swallowed."


def test_sigkill_tree_kills_root_when_child_enumeration_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kill a valid root handle when its children cannot be listed."""

    class FakeProcess:
        """A fake process for testing."""

        pid = 1234

        def __init__(self) -> None:
            self.killed = False

        def children(self, *, recursive: bool) -> list[FakeProcess]:
            """Return the child processes."""
            assert recursive, "Process-tree enumeration must be recursive."
            raise psutil.AccessDenied(pid=self.pid)

        def kill(self) -> None:
            """Kill the process."""
            self.killed = True

    proc = FakeProcess()
    monkeypatch.setattr(assemble.psutil, "Process", lambda _pid: proc)

    assemble._sigkill_tree(proc.pid, "vision", tag="viewer_demo")

    assert proc.killed, "The root process should still be killed."
