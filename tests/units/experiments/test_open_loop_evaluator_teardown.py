"""A dispatcher signal must not orphan the detached trial group.

The evaluator runs each trial through the shared isolated dispatcher
(``start_new_session``), which hides the trial from the terminal's
SIGINT: on Ctrl-C only the dispatcher is signalled, so unless it kills
the trial's process group on its way out, the trial's whole environment
(motors running) outlives the sweep. These tests interrupt the wait
with SIGTERM, Ctrl-C, and a trial crash, and assert the group is reaped
and its PID-registry record removed on every path.
"""

from __future__ import annotations

import io
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from experiments.open_loop_optimization.shared.evaluator import make_evaluator
from experiments.open_loop_optimization.shared.solver_types import Evaluator
from experiments.shared import isolated_run
from flowgames import pids


@pytest.fixture(autouse=True)
def _isolated_pid_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the PID registry out of the developer's real cache."""
    monkeypatch.setenv("FLOWGAMES_PID_DIR", str(tmp_path / "pids"))


class _FakeTrial:
    """A trial child whose wait is interrupted or fails, per the test."""

    def __init__(
        self,
        *,
        interrupt: BaseException | None = None,
        returncode: int = 0,
    ) -> None:
        """Configure the first wait's behavior.

        Args:
            interrupt: Exception the first wait raises (a SIGTERM is
                delivered to this process instead when it is ``None``
                and ``returncode`` is negative -- unused here).
            returncode: Exit status reported by a completed wait.
        """
        self.pid = 2**30  # Outside the Linux PID range; this child is a fake.
        self.stdout = io.StringIO("")
        self.stderr = io.StringIO("")
        self.returncode = returncode
        self._interrupt = interrupt
        self.waits = 0

    def wait(self, timeout: float | None = None) -> int:
        """Raise the configured interruption once, then report the exit.

        Args:
            timeout: Accepted for the Popen interface; unused.

        Returns:
            The configured exit status.
        """
        self.waits += 1
        if self.waits == 1 and self._interrupt is not None:
            raise self._interrupt
        return self.returncode


class _SigtermTrial(_FakeTrial):
    """A trial whose first wait is cut short by a SIGTERM to the runner."""

    def wait(self, timeout: float | None = None) -> int:
        """Signal this process on the first call, then report the exit.

        Args:
            timeout: Accepted for the Popen interface; unused.

        Returns:
            The configured exit status.
        """
        self.waits += 1
        if self.waits == 1:
            assert (
                signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL
            ), "the evaluator must install its handler before waiting"
            os.kill(os.getpid(), signal.SIGTERM)
        return self.returncode


def _evaluator_with(
    monkeypatch: pytest.MonkeyPatch, trial: _FakeTrial
) -> tuple[Evaluator, list[object]]:
    """Wire an evaluator to a fake trial and record group kills.

    Args:
        monkeypatch: Fixture used to stub the spawn and the group kill.
        trial: The fake child the evaluator will 'spawn'.

    Returns:
        The evaluator and the list group kills are recorded into.
    """
    killed: list[object] = []
    child_subprocess = SimpleNamespace(**vars(isolated_run.subprocess))
    child_subprocess.Popen = lambda *_a, **_k: trial
    monkeypatch.setattr(isolated_run, "subprocess", child_subprocess)
    monkeypatch.setattr(
        isolated_run,
        "kill_process_group",
        lambda proc, **_kw: killed.append(proc),
    )
    evaluate = make_evaluator(
        base_cfg=OmegaConf.create(
            {"n_episodes": 1, "max_steps_per_episode": 10}
        ),
        run_timestamp="test",
        run_one_module="tests.support.missing",
        trial_timeout_s=60.0,
    )
    return evaluate, killed


def test_sigterm_tears_down_the_trial_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Terminating the dispatcher kills the trial instead of orphaning it."""
    trial = _SigtermTrial()
    evaluate, killed = _evaluator_with(monkeypatch, trial)
    previous = signal.getsignal(signal.SIGTERM)

    with pytest.raises(SystemExit) as exit_info:
        evaluate({})

    assert killed == [
        trial
    ], "the trial's process group must be torn down on SIGTERM"
    assert exit_info.value.code == 128 + int(
        signal.SIGTERM
    ), f"the dispatcher must exit as terminated, got {exit_info.value.code}"
    assert (
        signal.getsignal(signal.SIGTERM) is previous
    ), "the evaluator must restore the handler it replaced"
    assert (
        not pids.load_records()
    ), "the reaped trial's registry record must be removed"


def test_ctrl_c_tears_down_the_trial_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ctrl-C in the dispatcher kills the detached trial group."""
    trial = _FakeTrial(interrupt=KeyboardInterrupt())
    evaluate, killed = _evaluator_with(monkeypatch, trial)

    with pytest.raises(SystemExit) as exit_info:
        evaluate({})

    assert killed == [
        trial
    ], "the trial's process group must be torn down on Ctrl-C"
    assert exit_info.value.code == 128 + int(
        signal.SIGINT
    ), f"the dispatcher must exit as interrupted, got {exit_info.value.code}"
    assert (
        not pids.load_records()
    ), "the reaped trial's registry record must be removed"


def test_crashed_trial_group_is_swept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A trial that dies non-zero still gets its group swept.

    A hard-crashed leader (e.g. OOM-killed) can leave the env nodes it
    spawned running in its group; the sweep must not rely on the
    leader's own teardown.
    """
    trial = _FakeTrial(returncode=3)
    evaluate, killed = _evaluator_with(monkeypatch, trial)

    scores = evaluate({})

    assert scores == {}, "a failed trial reports no scores"
    assert killed == [trial], "the crashed trial's process group must be swept"
    assert getattr(evaluate, "last_status", None) == {
        "status": "subprocess_failed",
        "returncode": 3,
    }, "the failure must be surfaced on last_status"
    assert (
        not pids.load_records()
    ), "the swept trial's registry record must be removed"
