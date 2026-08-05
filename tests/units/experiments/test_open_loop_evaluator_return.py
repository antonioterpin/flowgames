"""The subprocess evaluator returns when the trial exits, not at pipe EOF.

Each trial spawns a detached goggles logging host that inherits the
trial's stdout/stderr and keeps them open after the trial process exits,
while it finishes syncing the trial's W&B runs. ``Popen.communicate``
only returns at pipe EOF, so waiting on it serialized that background
sync into the sweep as tens of idle seconds between trials (issue #144).
These tests run trials through a fake ``run_one`` that leaves behind a
pipe-holding child, mimicking the host, and assert the evaluator still
returns as soon as the trial itself is done.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from experiments.open_loop_optimization.common.evaluator import (
    TEAM_SCORES_MARKER,
    make_evaluator,
)

#: Seconds the fake trial's lingering child keeps the pipes open. Must be
#: comfortably larger than _RETURN_BOUND_S so a regression to EOF-waiting
#: fails the assertions instead of just slowing the test down.
_LINGER_S = 20.0

#: Upper bound on one evaluate() call for a near-instant fake trial.
_RETURN_BOUND_S = 8.0

_FAKE_RUN_ONE = f"""
import json
import os
import subprocess
import sys

if __name__ == "__main__":
    print("fake trial console line", flush=True)
    subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep({_LINGER_S})"]
    )
    print("{TEAM_SCORES_MARKER} " + json.dumps({{"team_motor": 1.25}}))
    sys.stdout.flush()
    # Exit without interpreter cleanup: the lingering child is deliberate,
    # and Popen.__del__ would report it as a leaked subprocess on stderr.
    os._exit(0)
"""


def _lingering_evaluator(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Build an evaluator whose trials leave behind a pipe-holding child.

    Args:
        tmp_path: Directory the fake ``run_one`` module is written to.
        monkeypatch: Used to put that directory on the trial subprocess's
            ``PYTHONPATH``.

    Returns:
        An evaluator running the fake ``run_one`` module.
    """
    (tmp_path / "fake_lingering_run_one.py").write_text(_FAKE_RUN_ONE)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    return make_evaluator(
        base_cfg=OmegaConf.create(
            {"n_episodes": 1, "max_steps_per_episode": 10}
        ),
        run_timestamp="test",
        run_one_module="fake_lingering_run_one",
        trial_timeout_s=60.0,
    )


def test_evaluate_returns_when_trial_exits_despite_lingering_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One trial: scores come back promptly while the child holds the pipes.

    Args:
        tmp_path: pytest-provided directory for the fake ``run_one``.
        monkeypatch: pytest fixture for the ``PYTHONPATH`` override.
    """
    evaluate = _lingering_evaluator(tmp_path, monkeypatch)

    start = time.monotonic()
    scores = evaluate({})
    elapsed = time.monotonic() - start

    assert scores == {
        "team_motor": 1.25
    }, f"The trial's marker scores must come back intact, got {scores}"
    last_status = getattr(evaluate, "last_status", None)
    assert last_status == {
        "status": "ok"
    }, f"A clean trial must report ok, got {last_status}"
    assert elapsed < _RETURN_BOUND_S, (
        f"evaluate() must return when the trial exits, not wait out the "
        f"lingering child's pipes; took {elapsed:.1f}s"
    )


_FLAKY_PORT_RUN_ONE = f"""
import json
import os
import sys

_STAMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attempted")

if __name__ == "__main__":
    if not os.path.exists(_STAMP):
        open(_STAMP, "w").close()
        print("OSError: [Errno 98] Address already in use", file=sys.stderr)
        sys.exit(1)
    print("{TEAM_SCORES_MARKER} " + json.dumps({{"team_motor": 2.5}}))
"""

_ALWAYS_FAILING_RUN_ONE = """
import os
import sys

_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "attempts")

if __name__ == "__main__":
    with open(_LOG, "a") as f:
        f.write("attempt\\n")
    print("something unrelated broke", file=sys.stderr)
    sys.exit(1)
"""


def test_evaluate_retries_once_on_a_port_collision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A trial that lost the free-port race is retried and then scores.

    Args:
        tmp_path: pytest-provided directory for the fake ``run_one``.
        monkeypatch: pytest fixture for the ``PYTHONPATH`` override.
        capsys: pytest fixture capturing the evaluator's relayed output.
    """
    (tmp_path / "fake_flaky_port_run_one.py").write_text(_FLAKY_PORT_RUN_ONE)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    evaluate = make_evaluator(
        base_cfg=OmegaConf.create(
            {"n_episodes": 1, "max_steps_per_episode": 10}
        ),
        run_timestamp="test",
        run_one_module="fake_flaky_port_run_one",
        trial_timeout_s=60.0,
    )

    scores = evaluate({})

    assert scores == {
        "team_motor": 2.5
    }, f"The retried trial's scores must come back, got {scores}"
    last_status = getattr(evaluate, "last_status", None)
    assert last_status == {
        "status": "ok"
    }, f"A trial that succeeds on retry must report ok, got {last_status}"
    out = capsys.readouterr().out
    assert (
        "retrying on fresh ports" in out
    ), f"The retry must be visible in the evaluator's output, got {out!r}"


def test_evaluate_does_not_retry_failures_other_than_port_collisions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A genuine trial crash runs once and is recorded as failed.

    Args:
        tmp_path: pytest-provided directory for the fake ``run_one``.
        monkeypatch: pytest fixture for the ``PYTHONPATH`` override.
    """
    (tmp_path / "fake_failing_run_one.py").write_text(_ALWAYS_FAILING_RUN_ONE)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    evaluate = make_evaluator(
        base_cfg=OmegaConf.create(
            {"n_episodes": 1, "max_steps_per_episode": 10}
        ),
        run_timestamp="test",
        run_one_module="fake_failing_run_one",
        trial_timeout_s=60.0,
    )

    scores = evaluate({})

    assert scores == {}, f"A crashed trial must score empty, got {scores}"
    last_status = getattr(evaluate, "last_status", None) or {}
    assert (
        last_status.get("status") == "subprocess_failed"
    ), f"A crashed trial must report subprocess_failed, got {last_status}"
    attempts = (tmp_path / "attempts").read_text().splitlines()
    assert len(attempts) == 1, (
        f"A non-port-collision failure must not be retried, ran "
        f"{len(attempts)} times"
    )


def test_sequential_trials_are_not_serialized_by_lingering_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Back-to-back trials each start without waiting out the prior linger.

    Args:
        tmp_path: pytest-provided directory for the fake ``run_one``.
        monkeypatch: pytest fixture for the ``PYTHONPATH`` override.
    """
    evaluate = _lingering_evaluator(tmp_path, monkeypatch)

    start = time.monotonic()
    scores = [evaluate({}) for _ in range(2)]
    elapsed = time.monotonic() - start

    assert scores == [
        {"team_motor": 1.25},
        {"team_motor": 1.25},
    ], f"Both trials' marker scores must come back intact, got {scores}"
    assert elapsed < 2 * _RETURN_BOUND_S, (
        f"Each trial must return promptly after its process exits; two "
        f"trials took {elapsed:.1f}s"
    )
    # Both lingering children are still alive here, so neither trial's
    # return can have come from waiting out the linger window.
    assert elapsed < _LINGER_S, (
        f"Two trials took {elapsed:.1f}s, at least one waited out its "
        f"lingering child instead of returning at trial exit"
    )
