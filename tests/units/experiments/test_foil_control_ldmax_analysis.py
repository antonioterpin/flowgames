"""Episode measurements, warm-start search and report lifecycle tests.

A warm-start trial whose pose the foil would correct stays out of the model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest

from experiments.foil_control.setup_v1 import ldmax_analysis
from experiments.foil_control.setup_v1.configs.agents import (
    build_ldmax_analysis_agent_config,
)
from experiments.foil_control.setup_v1.ldmax_analysis import (
    EpisodeEvaluator,
)
from experiments.open_loop_optimization.foil_v1 import config as foil_config
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

_ACTION = "foil.target_angles"
_FORCES = "loadcell.forces"
_CONTROLS = [1.0, 0.28, -1.0, -1.0, -0.48, 1.0, 1.0]


class _FakeEnv:
    """Episodes of ``episode_steps`` steps, then the step that ends one.

    On an episode's n-th step, lift is n, drag n squared and the reward
    100 + n. The step that ends an episode brings forces and a reward no
    counted step has. After ``episodes`` episodes, a reset finds the run
    over.
    """

    def __init__(self, episode_steps: int, episodes: int = 10) -> None:
        self.episode_steps = episode_steps
        self.episodes = episodes
        self.events: list[str] = []
        self.actions: list[np.ndarray] = []
        self.n = 0

    def reset(
        self, *, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.events.count("reset") == self.episodes:
            raise FlowGamesRunDoneError("The run is over.")
        self.events.append("reset")
        self.n = 0
        assert options is not None, "Reset must receive the candidate"
        self.reset_options = options
        return {_FORCES: np.array([0.0, 1.0])}, {
            "reward": 100.0,
            "episode_elapsed_s": 0.0,
        }

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.events.append("step")
        self.actions.append(np.asarray(action[_ACTION]))
        self.n += 1
        if self.n > self.episode_steps:
            return {_FORCES: np.array([-999.0, 1.0])}, -999.0, False, True, {}
        n = float(self.n)
        return (
            {_FORCES: np.array([n, n**2])},
            100.0 + n,
            False,
            False,
            {"episode_elapsed_s": n / 30.0},
        )


def _pose(angles: list[float]) -> dict[str, float]:
    """A pose as BEACON hands it to its evaluator."""
    return {f"action_{i + 1}": angle for i, angle in enumerate(angles)}


def _evaluator(env: _FakeEnv) -> EpisodeEvaluator:
    """The evaluator on the fake environment, timed by its steps."""
    return EpisodeEvaluator(
        env,
        action_topic=_ACTION,
        actuator_node="foil",
        forces_topic=_FORCES,
    )


def test_each_pose_is_measured_in_an_episode_of_its_own() -> None:
    """The run's reset first, then the pose's steps, one episode per pose."""
    env = _FakeEnv(episode_steps=3)
    evaluator = _evaluator(env)

    evaluator(_pose(_CONTROLS))
    evaluator(_pose(_CONTROLS))

    episode = ["reset"] + ["step"] * 4
    assert env.events == episode * 2, f"Got {env.events}"


def test_the_controls_are_held_unchanged_every_step() -> None:
    """Every step of the episode, the ending one too, sends the pose."""
    env = _FakeEnv(episode_steps=3)

    _evaluator(env)(_pose(_CONTROLS))

    assert len(env.actions) == 4, f"3 steps and the ending one: {env.actions}"
    for action in env.actions:
        assert action == pytest.approx(
            _CONTROLS
        ), f"Forward the normalized controls unchanged, got {action}"


def test_all_observations_and_rewards_are_scored() -> None:
    """Reset's first sample counts; the repeated terminal sample does not."""
    env = _FakeEnv(episode_steps=5)
    scores = _evaluator(env)(_pose(_CONTROLS))
    lift = np.arange(6, dtype=float)
    drag = np.array([1.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    expected = {
        "n_readings": 6,
        "lift_mn": lift.mean(),
        "lift_std_mn": lift.std(),
        "drag_mn": drag.mean(),
        "drag_std_mn": drag.std(),
        "lift_to_drag": (lift / drag).mean(),
        "lift_to_drag_std": (lift / drag).std(),
        "mean_reward": 102.5,
    }
    assert scores == pytest.approx(
        expected
    ), "All episode samples must contribute to the score"
    assert env.reset_options["reset_steps"][0][0][1].data[
        "values"
    ] == pytest.approx(_CONTROLS), "The candidate must be supplied during reset"


def test_measure_returns_all_episode_samples() -> None:
    """Each sample retains its elapsed time and corresponding reward."""
    env = _FakeEnv(episode_steps=2)
    rows, rewards = _evaluator(env).measure(_pose(_CONTROLS))
    assert rows == pytest.approx(
        np.array([[0.0, 0.0, 1.0], [1 / 30, 1.0, 1.0], [2 / 30, 2.0, 4.0]])
    ), "Measurements must retain the initial sample and elapsed times"
    assert rewards == pytest.approx(
        [100.0, 101.0, 102.0]
    ), "Each observation must retain its reward"


def test_a_run_that_is_over_ends_the_measurement() -> None:
    """The reset that finds the run over is not caught here."""
    env = _FakeEnv(episode_steps=2, episodes=1)
    evaluator = _evaluator(env)
    evaluator(_pose(_CONTROLS))

    with pytest.raises(FlowGamesRunDoneError):
        evaluator(_pose(_CONTROLS))


_RANGE_DEG = 5.0
# The foil node's settings: a 10 deg range projected into a 35 mm wall.
_FOIL: dict[str, Any] = {
    "joint_nodes": [101, 102, 103, 104, 105, 106, 107],
    "max_angle_deg": 10.0,
    "wall_limit_mm": 35.0,
    "wall_violation": "project",
}
# Every joint at +10 deg: link 7's tip 58.9 mm across, past the wall.
_PAST_WALL_ID = "lift_to_drag_past_wall"


class _PoseEnv:
    """Episodes whose lift is 20 + the pose's angles summed, drag 4 mN.

    The reward is their ratio. Each episode is ``episode_steps`` steps,
    then the step that ends it; after ``episodes`` episodes, a reset finds
    the run over. Every episode's actions are kept.
    """

    def __init__(self, episode_steps: int, episodes: int) -> None:
        self.episode_steps = episode_steps
        self.episodes = episodes
        self.actions: list[list[np.ndarray]] = []
        self.closed = False

    def reset(
        self, *, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if len(self.actions) == self.episodes:
            raise FlowGamesRunDoneError("The run is over.")
        self.actions.append([])
        assert options is not None, "Reset must receive the candidate"
        lift = (
            20.0
            + float(
                np.asarray(options["reset_steps"][0][0][1].data["values"]).sum()
            )
            * _RANGE_DEG
        )
        return {_FORCES: np.array([lift, 4.0])}, {
            "reward": lift / 4.0,
            "episode_elapsed_s": 0.0,
        }

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        sent = np.asarray(action[_ACTION], dtype=float)
        self.actions[-1].append(sent)
        lift = 20.0 + float(sent.sum()) * _RANGE_DEG
        forces = np.array([lift, 4.0])
        ended = len(self.actions[-1]) > self.episode_steps
        return (
            {_FORCES: forces},
            lift / 4.0,
            False,
            ended,
            {"episode_elapsed_s": len(self.actions[-1]) / 30.0},
        )

    def finish_run(self) -> None:
        self.finished = True

    def close(self) -> None:
        self.closed = True


def _warm_start(tmp_path: Path, *, past_wall: bool = False) -> Path:
    """An earlier search's folder: 6 small poses, scored as _PoseEnv does.

    With ``past_wall``, a seventh trial records every joint at +1, a pose
    the foil would have moved onto the wall.
    """
    folder = tmp_path / "earlier_search"
    folder.mkdir()
    rng = np.random.default_rng(0)
    poses = [
        (f"lift_to_drag_{i:04d}", np.round(rng.uniform(-0.2, 0.2, 7), 1))
        for i in range(6)
    ]
    if past_wall:
        poses.append((_PAST_WALL_ID, np.ones(7)))
    lines = []
    for trial_id, pose in poses:
        lines.append(
            {
                "trial_id": trial_id,
                "params": {
                    f"action_{j + 1}": float(a) for j, a in enumerate(pose)
                },
                "scores": {
                    "lift_mn": 20.0 + float(pose.sum()) * _RANGE_DEG,
                    "drag_mn": 4.0,
                    "mean_reward": (20.0 + float(pose.sum()) * _RANGE_DEG)
                    / 4.0,
                },
                "extra": {"acquisition_mode": "init"},
            }
        )
    (folder / "trials.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines)
    )
    return folder


def _launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: _PoseEnv,
    budget: int = 3,
    objective: str | None = "lift_to_drag",
    *,
    past_wall: bool = False,
) -> Path:
    """Run the analysis on the fake environment; its run folder."""
    run = tmp_path / "run"
    config = build_ldmax_analysis_agent_config(
        warm_start=str(_warm_start(tmp_path, past_wall=past_wall)),
        obs_polling_freq=30.0,
        artifacts_dir=str(run),
        beacon={
            "budget": budget,
            "seed": 0,
            "candidate_pool_size": 100,
            "gp_n_iter": 5,
        },
        foil=_FOIL,
        objective=objective,
    )
    monkeypatch.setattr(ldmax_analysis, "make_env", lambda *args: env)
    # The fake environment ignores both configs.
    scope = "flowgames.experiments.open_loop_optimization"
    handler = f"test-analysis:{run}"
    gg.attach(gg.LocalStorageHandler(run, name=handler), scopes=[scope])
    try:
        ldmax_analysis.launch_ldmax_analysis_agent(
            config,
            agents_config=cast(Any, None),
            network_config=cast(Any, None),
        )
    finally:
        gg.detach(handler, scope)
        gg.finish()
    return run


def _sent_action(episode: list[np.ndarray]) -> list[float]:
    """The normalized controls held throughout an episode."""
    (pose,) = {tuple(np.round(a, 6)) for a in episode}
    return list(pose)


def test_the_search_starts_warm_and_measures_each_pick_in_an_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Warm-start candidates receive episode scores and a progress table."""
    report = MagicMock(wraps=ldmax_analysis.ldmax.log_report)
    monkeypatch.setattr(ldmax_analysis.ldmax, "log_report", report)
    env = _PoseEnv(episode_steps=4, episodes=3)

    run = _launch(monkeypatch, tmp_path, env, budget=3)

    trials = foil_config.read_trials(run)
    assert [t.extra["acquisition_mode"] for t in trials] == [
        "lift_to_drag"
    ] * 3, f"3 picks for lift over drag, no random poses: {trials}"
    earlier = {
        tuple(t.params.values())
        for t in foil_config.read_trials(tmp_path / "earlier_search")
    }
    picked = {tuple(t.params.values()) for t in trials}
    assert not earlier & picked, f"None measured again: {earlier & picked}"
    for trial, episode in zip(trials, env.actions, strict=False):
        assert _sent_action(episode) == pytest.approx(
            list(trial.params.values())
        ), f"Each pick held for its episode, {trial.trial_id}"
        assert (
            trial.scores["n_readings"] == 5
        ), "Initial observation and every step"
        assert trial.scores["mean_reward"] == pytest.approx(
            trial.scores["lift_mn"] / 4.0
        ), f"The episode's mean reward, got {trial.scores}"
    assert len(report.call_args.args[0]) == 3, "Log all completed trials"
    assert env.closed, "The agent closes its environment once the run is over"


def test_a_warm_start_pose_the_foil_would_move_stays_out_of_the_model(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Its forces belong to the pose the wall moved it to, not its own."""
    starts: list[list[str]] = []
    solver = ldmax_analysis.SOLVERS["beacon"]

    def recording(*args: Any, **kwargs: Any) -> Any:
        starts.append([trial.trial_id for trial in kwargs["start"]])
        return solver(*args, **kwargs)

    monkeypatch.setitem(ldmax_analysis.SOLVERS, "beacon", recording)
    env = _PoseEnv(episode_steps=4, episodes=3)

    _launch(monkeypatch, tmp_path, env, budget=3, past_wall=True)

    assert starts == [
        [f"lift_to_drag_{i:04d}" for i in range(6)]
    ], f"Only the 6 poses the foil held may start the model, got {starts}"
    assert env.closed, "The search runs to the end without the dropped trial"


def test_the_search_can_maximize_the_mean_episode_reward(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Picks rank episode rewards when the objective is the mean reward."""
    env = _PoseEnv(episode_steps=4, episodes=3)

    run = _launch(monkeypatch, tmp_path, env, budget=3, objective="mean_reward")

    trials = foil_config.read_trials(run)
    assert [t.extra["acquisition_mode"] for t in trials] == [
        "mean_reward"
    ] * 3, f"3 picks for the mean reward, no random poses: {trials}"
    assert env.closed, "The agent closes its environment once the run is over"


def test_the_search_can_keep_exploring_from_earlier_trials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without an objective, picks are novelty proposals, not random poses."""
    env = _PoseEnv(episode_steps=4, episodes=3)

    run = _launch(monkeypatch, tmp_path, env, budget=3, objective=None)

    trials = foil_config.read_trials(run)
    assert [t.extra["acquisition_mode"] for t in trials] == [
        "novelty"
    ] * 3, f"3 novelty picks after the warm start: {trials}"
    assert env.closed, "The agent closes its environment once the run is over"


def test_a_run_over_during_the_search_keeps_its_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """2 of 3 picks measured: kept and reported."""
    report = MagicMock(wraps=ldmax_analysis.ldmax.log_report)
    monkeypatch.setattr(ldmax_analysis.ldmax, "log_report", report)
    env = _PoseEnv(episode_steps=4, episodes=2)

    run = _launch(monkeypatch, tmp_path, env, budget=3)

    assert len(foil_config.read_trials(run)) == 2, "Both measured picks kept"
    assert (
        len(report.call_args.args[0]) == 2
    ), "Log completed trials after interruption"
    assert env.closed, "The agent closes its environment"


def test_the_search_finishes_without_extra_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Finishing the budget shuts down the run without extra resets."""
    env = _PoseEnv(episode_steps=4, episodes=5)

    _launch(monkeypatch, tmp_path, env, budget=3)

    assert len(env.actions) == 3, "Only the requested episodes run"
    assert env.finished, "The agent signals completion"
    assert env.closed, "The agent closes its environment once the run is over"


def test_episode_reset_and_steps_share_normalized_controls() -> None:
    """Analysis and unsteady searches send identical reset and step inputs."""
    env = _FakeEnv(episode_steps=3)
    _evaluator(env)(_pose(_CONTROLS))
    np.testing.assert_allclose(
        env.reset_options["reset_steps"][0][0][1].data["values"], _CONTROLS
    )
    for action in env.actions:
        np.testing.assert_allclose(action, _CONTROLS)
