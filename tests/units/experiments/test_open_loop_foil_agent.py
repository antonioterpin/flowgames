"""Tests for BEACON pose measurement and experiment lifecycle.

A fake environment returns the step number as lift and its square as
drag. Tests check settling, force averaging, episode completion and
preservation of completed measurements when a run ends early.
"""

from __future__ import annotations

import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import agent
from experiments.open_loop_optimization.shared.episode import (
    EpisodeEvaluator,
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.shared.kstx06plus_actions import JointActionMap
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

pytestmark = pytest.mark.usefixtures("trial_storage")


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
        self.reset_options: list[dict[str, Any]] = []

    def reset(
        self, *, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.reset_options.append(options or {})
        self.resets += 1
        if self.resets > self.max_episodes:
            raise FlowGamesRunDoneError("The run is over.")
        self.steps = 0
        return {_FORCES: np.array([0.0, 0.0])}, {"reward": 0.0}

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
        "forces_topic": _FORCES,
        "actuator_node": "foil",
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
    monkeypatch.setattr(agent, "make_env", lambda *args: env)
    # The fake environment ignores both configs.
    agent.launch_beacon_agent(
        config, agents_config=cast(Any, None), network_config=cast(Any, None)
    )


# --------------------------------------------------------------------- #
# One pose
# --------------------------------------------------------------------- #
def test_reset_prepares_the_pose_and_scoring_covers_the_episode() -> None:
    """Include the initial reset observation and every subsequent sample."""
    env = _FakeEnv(episode_steps=7)
    evaluate = agent.pose_evaluator(
        env,
        action_topic=_ACTION,
        actuator_node="foil",
        forces_topic=_FORCES,
        max_angle_deg=[5.0] * 7,
    )

    scores = evaluate(_pose(5.0, -2.5, 0.0, 1.0, -5.0, 2.0, 0.5))

    expected_action = np.array([1.0, -0.5, 0.0, 0.2, -1.0, 0.4, 0.1])
    assert len(env.actions) == 8, "Settling, measurement and a terminal step"
    assert all(
        np.allclose(a, expected_action) for a in env.actions
    ), "Every step must hold the pose, each joint as a fraction of 5 deg"
    [[(node, command)]] = env.reset_options[0]["reset_steps"]
    assert node == "foil", "Address the configured actuator"
    assert command.command == "set_actuators", "Move during reset"
    assert command.data["wait"], "Wait for the candidate before measuring"
    assert command.data["actuation_mode"] == "position", "Set joint angles"
    np.testing.assert_allclose(command.data["values"], expected_action)
    window = list(range(8))
    expected = {
        "mean_reward": 0.0,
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
    evaluator = agent.pose_evaluator(
        env,
        action_topic=_ACTION,
        actuator_node="foil",
        forces_topic=_FORCES,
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
    evaluate = agent.pose_evaluator(
        env,
        action_topic=_ACTION,
        actuator_node="foil",
        forces_topic=_FORCES,
        max_angle_deg=[10.0] * 7,
    )

    evaluate(_pose(10.0, -5.0, 0.0, 2.5, -10.0, 7.5, 1.0))

    expected_action = np.array([1.0, -0.5, 0.0, 0.25, -1.0, 0.75, 0.1])
    assert all(
        np.allclose(a, expected_action) for a in env.actions
    ), f"Each joint as a fraction of 10 deg, got {env.actions}"


def test_an_episode_without_observations_is_rejected() -> None:
    """Reject an empty episode instead of writing a fabricated score."""

    class EmptyEnv:
        def reset(self, **kwargs: Any) -> tuple[dict, dict]:
            return {}, {}

        def step(self, action: dict) -> tuple:
            return {}, 0.0, True, False, {}

    evaluate = EpisodeEvaluator(
        EmptyEnv(), policy=lambda *_: {}, summarize=lambda _: {}
    )
    with pytest.raises(IncompleteEpisodeError, match="no rewards"):
        evaluate({})


# --------------------------------------------------------------------- #
# The campaign
# --------------------------------------------------------------------- #
def test_a_campaign_measures_each_pose_in_its_own_episode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A completed search writes reports, terminates the episode and closes."""
    env = _FakeEnv(episode_steps=5)

    _launch(monkeypatch, env, _config(tmp_path))

    records = [asdict(trial) for trial in read_trials(tmp_path)]
    assert len(records) == 4, f"Expected 4 completed evaluations, got {records}"
    assert len(env.actions) == 4 * (
        5 + 1
    ), "Each pose has its own measurement and terminal step"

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

    records = [asdict(trial) for trial in read_trials(tmp_path)]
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

    lines = read_trials(tmp_path)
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


@pytest.mark.parametrize("simulated", ["true", "false"])
def test_objective_search_uses_the_same_episode_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, simulated: str
) -> None:
    """Backend selection cannot replace observations with model predictions."""
    monkeypatch.setenv("FLOWGAMES_SIM", simulated)
    env = _FakeEnv(episode_steps=5)
    _launch(monkeypatch, env, _config(tmp_path, objective="lift_to_drag"))
    records = [asdict(trial) for trial in read_trials(tmp_path)]
    assert [row["extra"]["acquisition_mode"] for row in records] == [
        "init"
    ] * 3 + ["lift_to_drag"], "Use objective acquisition after initialization"
    assert records[0]["scores"]["lift_mn"] == pytest.approx(
        2.5
    ), "Scores use every episode observation"
    assert records[0]["scores"]["drag_mn"] == pytest.approx(
        55 / 6
    ), "Use measured drag"
    assert env.resets == len(
        records
    ), "Measure each candidate in its own episode"
    assert env.finished, "Request environment shutdown"
    assert env.closed, "Close the shared environment"


def test_invalid_objective_is_rejected_before_opening_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An invalid objective cannot start device interaction."""

    def unexpected(*args: Any) -> None:
        pytest.fail("The environment must not open for an invalid objective")

    monkeypatch.setattr(agent, "make_env", unexpected)
    with pytest.raises(ValueError, match="Unknown foil objective"):
        agent.launch_beacon_agent(
            _config(tmp_path, objective="missing"),
            cast(Any, None),
            cast(Any, None),
        )


def test_reward_objective_models_returned_rewards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same pose agent optimizes rewards independently of force means."""

    class RewardEnv(_FakeEnv):
        def step(self, action: dict[str, np.ndarray]) -> tuple:
            obs, _, done, truncated, info = super().step(action)
            return obs, 10.0 * self.resets, done, truncated, info

    def unexpected(*args: Any) -> None:
        pytest.fail("A reward search must not emit a force-objective report")

    monkeypatch.setattr(agent.ldmax, "log_report", unexpected)
    env = RewardEnv(episode_steps=5)
    _launch(monkeypatch, env, _config(tmp_path, objective="mean_reward"))

    records = agent.foil_config.read_trials(tmp_path)
    assert [trial.scores["mean_reward"] for trial in records] == pytest.approx(
        [10 * episode * 5 / 6 for episode in range(1, 5)]
    ), "Optimize delivered rewards, including the initial zero reward"
    assert (
        records[-1].extra["acquisition_mode"] == "mean_reward"
    ), "Select candidates using the configured reward"
    assert set(records[-1].extra["predicted"]) == {
        "mean_reward"
    }, "Model the scalar reward instead of substituting force outputs"
    assert env.finished, "Finish through the existing agent lifecycle"
    assert env.closed, "Close the existing environment connection"


def test_pose_evaluator_inverts_sequential_controls() -> None:
    """Search parameters remain physical angles with conditional controls."""
    env = _FakeEnv(episode_steps=5)
    mapper = JointActionMap(
        [10.0] * 7, action_mapping="sequential", wall_limit_mm=25.0
    )
    requested = mapper.decode([0.8, -0.6, 0.4, 0.9, -0.7, 0.3, 0.1])
    evaluate = agent.pose_evaluator(
        env,
        action_topic=_ACTION,
        actuator_node="foil",
        forces_topic=_FORCES,
        max_angle_deg=[10.0] * 7,
        action_mapping="sequential",
        wall_limit_mm=25.0,
    )
    evaluate(_pose(*requested))
    assert env.actions, "Send the pose to the environment"
    np.testing.assert_allclose(
        mapper.decode(
            env.reset_options[0]["reset_steps"][0][0][1].data["values"]
        ),
        requested,
        atol=2e-6,
    )
    for command in env.actions:
        np.testing.assert_allclose(mapper.decode(command), requested, atol=2e-6)


def test_evaluation_uses_rewards_and_environment_metadata() -> None:
    """Aggregate returned rewards without deriving them from observations."""

    class RewardEnv:
        def reset(self, **kwargs: Any) -> tuple[dict, dict]:
            self.deliveries = iter([(6.0, False, 0.7), (99.0, True, 0.7)])
            return {}, {"reward": 2.0, "episode_elapsed_s": 0.1}

        def step(self, action: dict) -> tuple:
            reward, done, elapsed = next(self.deliveries)
            return {}, reward, done, False, {"episode_elapsed_s": elapsed}

    evaluate = EpisodeEvaluator(RewardEnv(), policy=lambda _: {})
    assert evaluate({}) == {
        "mean_reward": 4.0
    }, "Use the initial and step rewards, excluding the terminal repeat"
    evaluate.summarize = lambda samples: {
        "return": sum(sample.reward for sample in samples),
        "last_time": samples[-1].info["episode_elapsed_s"],
    }
    assert evaluate({}) == {
        "mean_reward": 4.0,
        "return": 8.0,
        "last_time": 0.7,
    }, "Trajectory analyses receive rewards and environment timing unchanged"
