"""Focused tests for env process-tree cleanup (shared assembly)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import psutil
import pytest

from experiments.viewer_demo.shared import assemble as demo_assemble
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
        "accessing process 'vision' failed" in capsys.readouterr().err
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


def test_publish_run_artifact_requires_the_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without FLOWGAMES_USE_WANDB no artifact logger is even built."""
    monkeypatch.delenv("FLOWGAMES_USE_WANDB", raising=False)
    spy = MagicMock()
    monkeypatch.setattr(demo_assemble.gg, "get_logger", spy)
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    demo_assemble._publish_run_artifact(run_dir, "run")

    spy.assert_not_called()


def test_publish_run_artifact_uploads_the_run_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With the opt-in and a run dir, the artifact carries the path."""
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    run_dir = tmp_path / "results/viewer_demo/20260810-120000"
    run_dir.mkdir(parents=True)
    metrics = MagicMock()
    monkeypatch.setattr(demo_assemble.gg, "get_logger", lambda *a, **k: metrics)

    demo_assemble._publish_run_artifact(run_dir, "20260810-120000")

    metrics.artifact.assert_called_once()
    payload = metrics.artifact.call_args.args[0]
    assert payload["path"] == str(
        run_dir
    ), "the artifact must upload the run directory byte-exact"
    assert (
        payload["name"] == "viewer-demo-20260810-120000"
    ), "the artifact name carries the run identity"
    assert (
        payload["type"] == "viewer-demo-run"
    ), "the artifact type identifies viewer-demo runs"
    assert (
        metrics.artifact.call_args.kwargs["async_mode"] is False
    ), "shutdown must wait for artifact delivery before closing goggles"


def test_publish_run_artifact_skips_a_missing_run_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A run that never wrote its directory publishes nothing."""
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    spy = MagicMock()
    monkeypatch.setattr(demo_assemble.gg, "get_logger", spy)

    demo_assemble._publish_run_artifact(tmp_path / "absent", "run")

    spy.assert_not_called()
