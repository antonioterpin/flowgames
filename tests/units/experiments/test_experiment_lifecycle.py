"""The shared experiment lifecycle must never orphan the component tree.

``portal`` kills a parent's children only through Python cleanup
(``atexit``); a default SIGTERM death skips all of it, leaving every
component process running with the hardware live. The lifecycle helper
must therefore map SIGTERM onto the same teardown Ctrl-C takes, guard
that teardown against further signals, and finish with the force-kill
sweep the other long-running entry points already run.
"""

from __future__ import annotations

import os
import signal
from collections.abc import Callable
from pathlib import Path

import pytest

import experiments.shared.experiment_lifecycle as lifecycle
from flowgames import pids


@pytest.fixture(autouse=True)
def _isolated_pid_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the PID registry out of the developer's real cache."""
    monkeypatch.setenv("FLOWGAMES_PID_DIR", str(tmp_path / "pids"))


class _FakeEnv:
    """An env whose wait is cut short by a SIGTERM to this process."""

    def __init__(self, **_kwargs: object) -> None:
        """Accept the constructor kwargs and start with no calls."""
        self.calls: list[str] = []

    def setup(self) -> None:
        """Record the setup call."""
        self.calls.append("setup")

    def wait_for_shutdown(self) -> bool:
        """Deliver a SIGTERM to this process mid-wait.

        Returns:
            True, though the signal handler raises before returning.
        """
        self.calls.append("wait")
        assert (
            signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
        ), "the lifecycle must install its SIGTERM handler before waiting"
        os.kill(os.getpid(), signal.SIGTERM)
        return True

    def request_shutdown(self, *, wait: bool) -> None:
        """Record the teardown request.

        Args:
            wait: Whether the caller asked to block on the teardown.
        """
        assert (
            signal.getsignal(signal.SIGINT) is signal.SIG_IGN
        ), "the teardown must be guarded against an impatient second Ctrl-C"
        self.calls.append(f"request_shutdown(wait={wait})")


def _run(
    monkeypatch: pytest.MonkeyPatch,
    *,
    finish: Callable[[], None] | None = None,
) -> tuple[_FakeEnv, list[str]]:
    """Run the lifecycle against the fake env, recording the teardown.

    Args:
        monkeypatch: Fixture used to stub the env, the sweep, and
            goggles.
        finish: Optional log-finalization behavior to exercise.

    Returns:
        The fake env and the recorded post-run teardown calls.
    """
    teardown: list[str] = []
    created: list[_FakeEnv] = []

    def _make_env(**kwargs: object) -> _FakeEnv:
        env = _FakeEnv(**kwargs)
        created.append(env)
        return env

    monkeypatch.setattr(lifecycle, "FlowGamesEnvironment", _make_env)
    monkeypatch.setattr(
        lifecycle,
        "force_kill_spawned",
        lambda env, tag: teardown.append(f"force_kill({tag})"),
    )

    def _finish() -> None:
        teardown.append("gg.finish")
        if finish is not None:
            finish()

    monkeypatch.setattr(lifecycle.gg, "finish", _finish)

    lifecycle.run_flowgames_experiment(
        experiment_name="test",
        training_run_name="test_run",
        network_config=object(),  # type: ignore[arg-type] - opaque to the fake
        process_configs={},
        env_config={},
        launcher_fns={},
        reward_fns={},
        agents_config=object(),  # type: ignore[arg-type] - opaque to the fake
        log_tag="lifecycle_test",
    )
    return created[0], teardown


def test_sigterm_takes_the_full_teardown_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A `kill` unwinds through request_shutdown + sweep, then returns."""
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    env, teardown = _run(monkeypatch)

    assert env.calls == [
        "setup",
        "wait",
        "request_shutdown(wait=True)",
    ], f"SIGTERM must unwind into the ordered teardown, got {env.calls}"
    assert teardown == ["force_kill(lifecycle_test)", "gg.finish"], (
        "the teardown must end with the force-kill sweep and then "
        f"goggles, got {teardown}"
    )
    assert (
        signal.getsignal(signal.SIGINT) is previous_sigint
    ), "the lifecycle must restore the SIGINT handler it replaced"
    assert (
        signal.getsignal(signal.SIGTERM) is previous_sigterm
    ), "the lifecycle must restore the SIGTERM handler it replaced"
    records = pids.load_records()
    assert [record.name for record in records] == [
        "experiment:lifecycle_test"
    ], "the run must register itself for post-crash recovery"
    assert records[0].pid == os.getpid(), (
        "the record must point at the dispatcher process itself; its "
        "atexit hook removes it on clean interpreter exit"
    )


@pytest.mark.parametrize("error_type", [KeyboardInterrupt, RuntimeError])
def test_log_sync_failure_leaves_signal_handlers_restored(
    monkeypatch: pytest.MonkeyPatch, error_type: type[BaseException]
) -> None:
    """Log sync is interruptible after cleanup and cannot swallow signals."""
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    def _fail_sync() -> None:
        assert (
            signal.getsignal(signal.SIGINT) is previous_sigint
        ), "Ctrl-C must be restored before waiting for log synchronization"
        assert (
            signal.getsignal(signal.SIGTERM) is previous_sigterm
        ), "SIGTERM must be restored once the component tree is reaped"
        raise error_type("log sync failed")

    try:
        if error_type is KeyboardInterrupt:
            _, teardown = _run(monkeypatch, finish=_fail_sync)
            assert teardown == [
                "force_kill(lifecycle_test)",
                "gg.finish",
            ], "Abandoning log sync must happen after the process sweep"
        else:
            with pytest.raises(RuntimeError, match="log sync failed"):
                _run(monkeypatch, finish=_fail_sync)
        assert (
            signal.getsignal(signal.SIGINT) is previous_sigint
        ), "Log failures must not leave SIGINT ignored"
        assert (
            signal.getsignal(signal.SIGTERM) is previous_sigterm
        ), "Log failures must not leave SIGTERM ignored"
    finally:
        signal.signal(signal.SIGINT, previous_sigint)
        signal.signal(signal.SIGTERM, previous_sigterm)
