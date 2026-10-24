"""Tests for BEACON's session on the foil (open_loop_optimization, foil_v1).

In a run, BEACON is the foil experiment's agent: it measures one pose at
a time through the environment, holding the pose's targets for its
settle steps, then averaging the load cell's forces over its window,
while the flow keeps running. The campaign writes its trials as it goes,
draws the boundary, and takes the one spare step that ends the episode.
These tests drive it with a fake environment whose lift is the step's
number and whose drag is its square.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("gpytorch", reason="Requires the beacon extra")

from experiments.open_loop_optimization.foil_v1 import session
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

_ACTION = "foil.target_angles"
_FORCES = "loadcell.forces"


class _FakeEnv:
    """An environment whose lift is the step's number, its drag the square.

    Its episode ends on the step after ``episode_steps``; after that a
    reset finds the run over.
    """

    def __init__(self, episode_steps: int) -> None:
        self.episode_steps = episode_steps
        self.actions: list[np.ndarray] = []
        self.resets = 0
        self.closed = False

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.resets += 1
        if self.resets > 1:
            raise FlowGamesRunDoneError("The run is over.")
        return {}, {}

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.actions.append(np.asarray(action[_ACTION]))
        n = float(len(self.actions))
        observation = {
            "foil.joint_angles": self.actions[-1] * 5.0,
            _FORCES: np.array([n, n**2]),
        }
        return (
            observation,
            0.0,
            len(self.actions) > self.episode_steps,
            False,
            {},
        )

    def close(self) -> None:
        self.closed = True


def _pose(*angles: float) -> dict[str, float]:
    """A pose as BEACON hands it to its evaluator."""
    return {f"joint_{i + 1}": angle for i, angle in enumerate(angles)}


def _config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """A short campaign's agent config."""
    config: dict[str, Any] = {
        "env_wrapper_config": {"action_descriptions": {_ACTION: {}}},
        "settle_steps": 2,
        "window_steps": 3,
        "forces_topic": _FORCES,
        "wall_limit_mm": 25.0,
        "artifacts_dir": str(tmp_path),
        "beacon": {
            "budget": 4,
            "init_size": 3,
            "candidate_pool_size": 100,
            "gp_n_iter": 5,
        },
    }
    config.update(overrides)
    return config


def _launch(
    monkeypatch: pytest.MonkeyPatch, env: _FakeEnv, config: dict[str, Any]
) -> None:
    """Run the agent on the fake environment."""
    monkeypatch.setattr(session, "make_env", lambda *args: env)
    # The fake environment ignores both configs.
    session.launch_beacon_agent(
        config, agents_config=cast(Any, None), network_config=cast(Any, None)
    )


# --------------------------------------------------------------------- #
# One pose
# --------------------------------------------------------------------- #
def test_a_pose_is_held_then_averaged_over_its_window_only() -> None:
    """Settle steps are discarded; the window gives the mean and spread."""
    env = _FakeEnv(episode_steps=100)
    evaluate = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=3,
        window_steps=4,
    )

    scores = evaluate(_pose(5.0, -2.5, 0.0, 1.0, -5.0, 2.0, 0.5))

    expected_action = np.array([1.0, -0.5, 0.0, 0.2, -1.0, 0.4, 0.1])
    assert (
        len(env.actions) == 7
    ), f"Settle 3 + window 4 steps, got {env.actions}"
    assert all(
        np.allclose(a, expected_action) for a in env.actions
    ), "Every step must hold the pose, each joint as a fraction of 5 deg"
    window = [4.0, 5.0, 6.0, 7.0]
    expected = {
        "lift_mn": statistics.fmean(window),
        "drag_mn": statistics.fmean([w**2 for w in window]),
        "lift_std_mn": statistics.pstdev(window),
        "drag_std_mn": statistics.pstdev([w**2 for w in window]),
    }
    assert scores == pytest.approx(
        expected
    ), f"Expected the window's {expected}, got {scores}"


def test_an_episode_that_ends_mid_pose_ends_the_campaign() -> None:
    """The environment ended the run: there is nothing left to measure."""
    env = _FakeEnv(episode_steps=4)
    evaluate = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=3,
        window_steps=4,
    )

    with pytest.raises(session.RunOverError):
        evaluate(_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))


# --------------------------------------------------------------------- #
# The campaign
# --------------------------------------------------------------------- #
def test_a_campaign_measures_its_poses_then_ends_the_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4 poses of 5 steps, the spare step, the boundary, then it closes."""
    env = _FakeEnv(episode_steps=4 * 5)

    _launch(monkeypatch, env, _config(tmp_path))

    records = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4, f"BEACON measures its 4 poses, got {records}"
    assert (
        len(env.actions) == 4 * 5 + 1
    ), f"4 poses of 5 steps, then the spare step, got {len(env.actions)}"
    assert (
        tmp_path / "boundary.csv"
    ).exists(), "The campaign draws its boundary"
    assert env.closed, "The agent closes its environment"
    poses = np.array(
        [[r["params"][f"joint_{i}"] for i in range(1, 8)] for r in records]
    )
    assert np.all(np.abs(poses) <= 5.0 + 1e-9), "Every pose stays in the box"


def test_a_run_that_ends_early_keeps_what_was_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two poses done, the third cut short: two trials kept, env closed."""
    env = _FakeEnv(episode_steps=2 * 5 + 2)

    _launch(monkeypatch, env, _config(tmp_path))

    lines = (tmp_path / "trials.jsonl").read_text().splitlines()
    assert len(lines) == 2, f"The two finished poses are kept, got {lines}"
    assert env.closed, "The agent closes its environment"
