"""The subprocess evaluator returns when the trial exits, not at pipe EOF.

Each trial spawns a detached goggles logging host that inherits the
trial's stdout/stderr and keeps them open after the trial process exits,
while it finishes syncing the trial's W&B runs. ``Popen.communicate``
only returns at pipe EOF, so waiting on it serialized that background
sync into the sweep as tens of idle seconds between trials.
These tests run trials through a fake ``run_one`` that leaves behind a
pipe-holding child, mimicking the host, and assert the evaluator still
returns as soon as the trial itself is done.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path

import pytest
from omegaconf import OmegaConf

import experiments.open_loop_optimization.common.evaluator as evaluator_module
from experiments.open_loop_optimization.common.evaluator import (
    TEAM_SCORES_MARKER,
    make_evaluator,
)
from experiments.shared import isolated_run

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


def test_trial_ports_are_distinct_and_below_the_ephemeral_range() -> None:
    """One trial's ports never collide with each other or outbound churn.

    Ports handed to a trial come from below the kernel's ephemeral range:
    a port from ``bind(("", 0))`` shares the pool every outgoing TCP
    connection allocates from, so on a machine with active W&B uploads a
    just-released port can be taken as a source port before the trial
    binds it. Distinctness within one draw guards the trial against
    binding the same port for two of its own nodes.
    """
    ports = evaluator_module._free_ports(16)

    assert len(set(ports)) == 16, f"Ports must be distinct, got {ports}"
    floor = isolated_run.ephemeral_floor()
    outside = [p for p in ports if not (20000 <= p < floor)]
    assert outside == [], (
        f"All ports must sit in [20000, ephemeral floor {floor}), these "
        f"do not: {outside}"
    )


def test_free_ports_waits_and_retries_when_the_band_is_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exhausted band stalls the sweep visibly instead of crashing it.

    A crashed sweep loses every remaining trial; port pressure is
    transient (other trials and services release theirs), so allocation
    warns, waits, and rescans until it succeeds.
    """
    # Claim two adjacent ports to serve as a fully-blocked two-port band.
    while True:
        first = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        first.bind(("", 0))
        low = first.getsockname()[1]
        second = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            second.bind(("", low + 1))
            break
        except OSError:
            first.close()
    blockers = [first, second]
    monkeypatch.setattr(evaluator_module, "_PORT_SCAN_LOW", low)
    monkeypatch.setattr(isolated_run, "ephemeral_floor", lambda: low + 2)

    waits: list[float] = []

    def release_and_record(seconds: float) -> None:
        waits.append(seconds)
        for blocker in blockers:
            blocker.close()
        blockers.clear()

    monkeypatch.setattr(evaluator_module, "_retry_sleep", release_and_record)

    ports = evaluator_module._free_ports(1)

    assert waits == [
        evaluator_module._PORT_RETRY_WAIT_S
    ], f"Allocation must wait out an exhausted band, waited {waits}"
    assert ports, "The retry must succeed once ports free up"
    assert (
        low <= ports[0] < low + 2
    ), f"The retried port must come from the band, got {ports}"


def test_free_ports_skips_a_port_that_is_already_bound() -> None:
    """A port something else holds is never handed to a trial."""
    taken = evaluator_module._free_ports(1)[0]
    holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        holder.bind(("", taken))
        # The scan starts at a random offset; drawing a large batch makes
        # it overwhelmingly likely to sweep past the held port either way.
        ports = evaluator_module._free_ports(512)
        assert (
            taken not in ports
        ), f"Port {taken} is bound by another socket and must be skipped"
    finally:
        holder.close()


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
