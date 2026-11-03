"""Tests for BEACON pose measurement and experiment lifecycle.

A fake environment returns the step number as lift and its square as
drag. Tests check settling, force averaging, episode completion and
preservation of completed measurements when a run ends early.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import session
from experiments.open_loop_optimization.shared.episode import (
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)
from experiments.shared.composition import load_shared_config
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.loadcell.raw_log import RawLogWriter, RawReadings

_ACTION = "foil.target_angles"
_FORCES = "loadcell.forces"


class _FakeEnv:
    """Return deterministic forces from the current step number.

    Each episode ends after ``episode_steps``. Resets beyond the episode
    budget raise the run-complete exception.
    """

    def __init__(self, episode_steps: int, max_episodes: int = 4) -> None:
        self.episode_steps = episode_steps
        self.max_episodes = max_episodes
        self.steps = 0
        self.finished = False
        self.actions: list[np.ndarray] = []
        self.resets = 0
        self.closed = False

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.resets += 1
        if self.resets > self.max_episodes:
            raise FlowGamesRunDoneError("The run is over.")
        self.steps = 0
        return {}, {}

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.steps += 1
        self.actions.append(np.asarray(action[_ACTION]))
        n = float(len(self.actions))
        observation = {
            "foil.joint_angles": self.actions[-1] * 5.0,
            _FORCES: np.array([n, n**2]),
        }
        return (
            observation,
            0.0,
            self.steps > self.episode_steps,
            False,
            {},
        )

    def finish_run(self) -> None:
        self.finished = True

    def close(self) -> None:
        self.closed = True


def _pose(*angles: float) -> dict[str, float]:
    """Build a joint-angle mapping for the pose evaluator."""
    return {f"joint_{i + 1}": angle for i, angle in enumerate(angles)}


def _config(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    """Build an agent configuration for a short search."""
    config: dict[str, Any] = {
        "env_wrapper_config": {"action_descriptions": {_ACTION: {}}},
        "settle_steps": 2,
        "window_steps": 3,
        "forces_topic": _FORCES,
        "foil": load_shared_config("kstx06plus"),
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
    """Compute force statistics from the averaging window only."""
    env = _FakeEnv(episode_steps=7)
    evaluate = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=3,
        window_steps=4,
        max_angle_deg=[5.0] * 7,
    )

    scores = evaluate(_pose(5.0, -2.5, 0.0, 1.0, -5.0, 2.0, 0.5))

    expected_action = np.array([1.0, -0.5, 0.0, 0.2, -1.0, 0.4, 0.1])
    assert len(env.actions) == 8, "Settling, measurement and a terminal step"
    assert all(
        np.allclose(a, expected_action) for a in env.actions
    ), "Every step must hold the pose, each joint as a fraction of 5 deg"
    window = [4.0, 5.0, 6.0, 7.0]
    expected = {
        "n_readings": len(window),
        "lift_mn": statistics.fmean(window),
        "drag_mn": statistics.fmean([w**2 for w in window]),
        "lift_std_mn": statistics.pstdev(window),
        "drag_std_mn": statistics.pstdev([w**2 for w in window]),
    }
    assert scores == pytest.approx(
        expected
    ), f"Expected the window's {expected}, got {scores}"


def test_pose_actions_use_configured_joint_scales() -> None:
    """Narrowed actuator limits must not change the requested geometric pose."""
    env = _FakeEnv(episode_steps=10)
    evaluator = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=0,
        window_steps=1,
        max_angle_deg=[2.0] * 7,
    )
    evaluator({f"joint_{i + 1}": 1.0 for i in range(7)})
    assert np.allclose(
        env.actions[0], 0.5
    ), "Normalize by configured angle limits"


def test_a_pose_is_sent_as_a_fraction_of_the_runs_joint_range() -> None:
    """With the joints' range at 10 deg, +10 deg is +1 and 5 deg is 0.5.

    The foil's driver turns an action into ``action * range``, so BEACON
    must divide by the same range the run gave the joints.
    """
    env = _FakeEnv(episode_steps=100)
    evaluate = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=1,
        window_steps=1,
        max_angle_deg=[10.0] * 7,
    )

    evaluate(_pose(10.0, -5.0, 0.0, 2.5, -10.0, 7.5, 1.0))

    expected_action = np.array([1.0, -0.5, 0.0, 0.25, -1.0, 0.75, 0.1])
    assert all(
        np.allclose(a, expected_action) for a in env.actions
    ), f"Each joint as a fraction of 10 deg, got {env.actions}"


def test_an_episode_that_ends_mid_pose_ends_the_campaign() -> None:
    """Episode termination interrupts the current pose evaluation."""
    env = _FakeEnv(episode_steps=4)
    evaluate = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=3,
        window_steps=4,
        max_angle_deg=[5.0] * 7,
    )

    with pytest.raises(IncompleteEpisodeError, match="measurement window"):
        evaluate(_pose(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))


# --------------------------------------------------------------------- #
# The campaign
# --------------------------------------------------------------------- #
def test_a_campaign_measures_each_pose_in_its_own_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed search writes reports, terminates the episode and closes."""
    env = _FakeEnv(episode_steps=5)

    _launch(monkeypatch, env, _config(tmp_path))

    records = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4, f"Expected 4 completed evaluations, got {records}"
    assert len(env.actions) == 4 * (
        5 + 1
    ), "Each pose has its own measurement and terminal step"
    assert (
        tmp_path / "boundary.csv"
    ).exists(), "The search must write a boundary report"
    assert env.closed, "The agent closes"
    assert env.finished, "The agent requests shutdown"
    assert env.resets == len(records), "Exactly one reset per evaluated pose"
    poses = np.array(
        [[r["params"][f"joint_{i}"] for i in range(1, 8)] for r in records]
    )
    assert np.all(
        np.abs(poses) <= 5.0 + 1e-9
    ), "Joint angles must stay within actuator limits"


def test_a_campaign_searches_the_runs_joint_range(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At 10 deg, poses fill the wider box and go out as fractions of it."""
    env = _FakeEnv(episode_steps=5)

    _launch(
        monkeypatch,
        env,
        _config(
            tmp_path,
            foil={**load_shared_config("kstx06plus"), "max_angle_deg": 10.0},
        ),
    )

    records = [
        json.loads(line)
        for line in (tmp_path / "trials.jsonl").read_text().splitlines()
    ]
    poses = np.array(
        [[r["params"][f"joint_{i}"] for i in range(1, 8)] for r in records]
    )
    assert np.all(np.abs(poses) <= 10.0 + 1e-9), "Every pose stays in the box"
    assert np.any(np.abs(poses) > 5.0), f"The box is wider than 5 deg: {poses}"
    for pose in poses:
        assert any(
            np.allclose(action, pose / 10.0, atol=1e-6)
            for action in env.actions
        ), f"Pose {pose} must be sent as a fraction of 10 deg: {env.actions}"


def test_a_run_that_ends_early_keeps_what_was_measured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interruption preserves completed trials and closes the environment."""
    env = _FakeEnv(episode_steps=5, max_episodes=2)

    _launch(monkeypatch, env, _config(tmp_path))

    lines = (tmp_path / "trials.jsonl").read_text().splitlines()
    assert len(lines) == 2, f"The two finished poses are kept, got {lines}"
    assert env.closed, "The agent closes its environment"


def test_candidate_exhaustion_finishes_without_extra_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No extra reset is needed when selection ends before the budget."""
    monkeypatch.setattr(BeaconSolver, "_pool", lambda *_: np.empty((0, 7)))
    env = _FakeEnv(episode_steps=5)
    _launch(monkeypatch, env, _config(tmp_path))
    assert env.resets == 3, "Only the initial sample was evaluated"
    assert env.finished, "Request shutdown with unused episode budget"
    assert env.closed, "Release the environment connection"


@pytest.mark.parametrize("settle_steps", [0, 2])
@pytest.mark.parametrize("invalid", [False, True])
def test_raw_measurement_uses_the_whole_timed_window(
    tmp_path: Path, settle_steps: int, invalid: bool
) -> None:
    """Measure the whole raw window, excluding neutral and terminal steps."""
    path = tmp_path / "raw/log.jsonl"
    writer = RawLogWriter(path)
    times = np.arange(0, 10, 0.25)
    for timestamp in times:
        forces = [np.nan, np.nan] if invalid else [timestamp, 2 * timestamp]
        writer.write(float(timestamp), np.array(forces))
    writer.close()
    env = _FakeEnv(episode_steps=settle_steps + 3 + 2)
    evaluator = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=settle_steps,
        window_steps=3,
        neutral_steps=2,
        readings=RawReadings(path),
        clock=lambda: float(len(env.actions)),
    )

    scores = evaluator(_pose(*([1.0] * 7)))

    selected = times[(times >= settle_steps) & (times <= settle_steps + 3)]
    if invalid:
        assert scores["n_readings"] == 0, "Invalid readings are not counted"
        assert np.isnan(scores["lift_mn"]), "Missing forces remain unknown"
    else:
        assert scores["n_readings"] == len(selected), "Use raw sampling rate"
        assert scores["lift_mn"] == pytest.approx(selected.mean()), "Raw lift"
        assert scores["drag_mn"] == pytest.approx(
            2 * selected.mean()
        ), "Raw drag"
    assert all(
        np.allclose(action, 0) for action in env.actions[-3:]
    ), "The rest and terminal action are neutral"


@pytest.mark.parametrize("stop_after", [2, 3])
def test_interruption_preserves_only_complete_measurements(
    monkeypatch: pytest.MonkeyPatch, stop_after: int
) -> None:
    """Stopping during rest preserves a window; stopping during it does not."""
    env = _FakeEnv(episode_steps=6)
    original_step = env.step

    def interrupt(action: dict[str, np.ndarray]) -> Any:
        if env.steps >= stop_after:
            raise FlowGamesRunDoneError("Interrupted")
        return original_step(action)

    monkeypatch.setattr(env, "step", interrupt)
    evaluator = session.pose_evaluator(
        env,
        action_topic=_ACTION,
        forces_topic=_FORCES,
        settle_steps=1,
        window_steps=2,
        neutral_steps=3,
    )
    pose = _pose(*([0.0] * 7))
    if stop_after < 3:
        with pytest.raises(FlowGamesRunDoneError):
            evaluator(pose)
    else:
        assert evaluator(pose)["n_readings"] == 2, "Keep the completed window"
