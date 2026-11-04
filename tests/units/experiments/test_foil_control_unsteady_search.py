"""Tests for force fluctuations, joint tracking and search lifecycle."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import goggles as gg
import numpy as np
import pytest

from experiments.foil_control.setup_v1 import unsteady_search
from experiments.foil_control.setup_v1.configs.agents import (
    build_unsteady_search_agent_config,
)
from experiments.foil_control.setup_v1.ldmax_analysis import (
    EpisodeEvaluator,
    episode_scores,
)
from experiments.foil_control.setup_v1.unsteady_search import (
    SpreadEvaluator,
    detrended_spread,
    running_spreads,
)
from experiments.open_loop_optimization.foil_v1 import config as foil_config
from experiments.open_loop_optimization.foil_v1.config import JOINTS
from experiments.shared.composition import load_shared_config
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

_ACTION = "foil.target_angles"
_FORCES = "loadcell.forces"
_JOINTS = "foil.joint_angles"
_POSE = [5.0, 1.4, -5.0, -5.0, -2.4, 5.0, 5.0]
_PATTERN = [1.0, -1.0, -1.0, 1.0]
# The counted steps' lift and drag: a line and the pattern, drag's twice.
_LIFT = [5.0 + 2.0 * k + r for k, r in enumerate(_PATTERN)]
_DRAG = [3.0 + 0.5 * k + 2.0 * r for k, r in enumerate(_PATTERN)]


class _SpreadEnv:
    """Episodes playing ``lift``, ``drag`` and joint ``errors``, step by step.

    Step n of an episode (from 1) observes the n-th lift and drag, and
    the pose with the n-th error added to joint 3; its reward is 100 + n.
    The step after the last ends the episode.
    """

    def __init__(
        self,
        lift: list[float],
        drag: list[float],
        errors: list[float] | None = None,
    ) -> None:
        self.lift = lift
        self.drag = drag
        self.errors = errors or [0.0] * len(lift)
        self.steps = 0
        self.n = 0

    def reset(
        self, *, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.n = 0
        self.reset_options = options
        if not self.lift:
            return {}, {}
        obs, reward, *_ = self.step({})
        self.steps = 0
        return obs, {
            "reward": reward,
            "episode_started_s": 0.0,
            "episode_elapsed_s": 0.0,
        }

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        self.steps += 1
        self.n += 1
        if self.n > len(self.lift):
            ending = {_FORCES: np.array([-999.0, 1.0]), _JOINTS: np.zeros(7)}
            return ending, -999.0, False, True, {}
        angles = np.array(_POSE)
        angles[2] += self.errors[self.n - 1]
        observation = {
            _FORCES: np.array([self.lift[self.n - 1], self.drag[self.n - 1]]),
            _JOINTS: angles,
        }
        return (
            observation,
            100.0 + self.n,
            False,
            False,
            {"episode_elapsed_s": (self.n - 1) / 30.0},
        )


def _pose(angles: list[float]) -> dict[str, float]:
    """A pose as BEACON hands it to its evaluator."""
    return {joint: angle for joint, angle in zip(JOINTS, angles)}


def _episodes(
    env: _SpreadEnv, joints_topic: str | None = _JOINTS
) -> EpisodeEvaluator:
    """The episode evaluator on the fake environment."""
    return EpisodeEvaluator(
        env,
        action_topic=_ACTION,
        actuator_node="foil",
        forces_topic=_FORCES,
        max_angle_deg=[10.0] * 7,
        joints_topic=joints_topic,
    )


class _Readings:
    """A raw log: 100 readings a second, lift and drag swinging each one.

    Lift is 20 + ``lift_swing`` (-1)^k and drag 4 + ``drag_swing`` (-1)^k
    at the k-th reading, so the spread of two consecutive readings is the
    swing. Episode start times are kept.
    """

    def __init__(self, lift_swing: float = 1.0, drag_swing: float = 2.0):
        self.lift_swing = lift_swing
        self.drag_swing = drag_swing
        self.starts: list[float] = []

    def episode(self, start_s: float) -> np.ndarray:
        self.starts.append(start_s)
        k = np.arange(101)
        sign = (-1.0) ** k
        return np.column_stack(
            [k / 100, 20 + self.lift_swing * sign, 4 + self.drag_swing * sign]
        )


def _scores(
    env: _SpreadEnv,
    reject_deg: float = 0.5,
    readings: _Readings | None = None,
) -> dict[str, float]:
    """The pose's scores: the fake environment, a swinging raw log.

    Each reading spread over 2 in a row (none averaged first), so lift's
    spread is its swing, 1, and drag's 2, unless ``readings`` says else.
    """
    evaluator = SpreadEvaluator(
        _episodes(env),
        cast(Any, readings or _Readings()),
        reject_deg=reject_deg,
        average_readings=1,
        window_readings=2,
    )
    return dict(evaluator(_pose(_POSE)))


# --------------------------------------------------------------------- #
# The spread round the line
# --------------------------------------------------------------------- #
def test_a_straight_line_has_no_spread_round_itself() -> None:
    """A steady drift is not a fluctuation."""
    times = np.arange(10) / 30.0

    assert detrended_spread(times, 3.0 + 2.0 * times) == pytest.approx(
        0.0, abs=1e-12
    ), "A line has no spread round itself"


def test_the_spread_is_taken_round_the_line_not_the_mean() -> None:
    """The pattern's spread, 1, whatever the drift under it."""
    times = np.arange(4) / 30.0
    values = np.array(_LIFT)

    spread = detrended_spread(times, values)

    assert spread == pytest.approx(1.0), f"Got {spread}"
    assert values.std() > 1.5, "Round the mean, the drift would count"


def test_fewer_than_three_readings_have_no_spread() -> None:
    """Two points always sit on a line: there is nothing to measure."""
    spread = detrended_spread(np.array([0.0, 1.0]), np.array([4.0, 9.0]))

    assert math.isnan(spread), f"Got {spread}"


# --------------------------------------------------------------------- #
# The running spread of the raw readings
# --------------------------------------------------------------------- #
def _raw(lift: np.ndarray, drag: np.ndarray | None = None) -> np.ndarray:
    """Rows of (time, lift, drag) at 100 readings a second, from 0 s."""
    drag = np.zeros_like(lift) if drag is None else drag
    return np.column_stack([np.arange(len(lift)) / 100, lift, drag])


def _spreads(rows: np.ndarray) -> tuple[float, float, int]:
    """The setup's settings: 5 readings averaged, spread over 100."""
    return running_spreads(rows, average_readings=5, window_readings=100)


def test_the_wake_counts_and_a_slow_drift_hardly_does() -> None:
    """A 3 Hz wave of 4 mN on a 0.05 Hz swing of 5 mN: the wave's spread.

    A sine's spread is its amplitude over root 2; the 5-reading average
    keeps 96% of 3 Hz. The slow swing falls inside each 1 s window's mean.
    """
    t = np.arange(int(10.0 * 100)) / 100
    lift = 4.0 * np.sin(2 * np.pi * 3.0 * t) + 5.0 * np.sin(
        2 * np.pi * 0.05 * t
    )

    lift_spread, _, _ = _spreads(_raw(lift))

    expected = 4.0 / math.sqrt(2) * abs(np.sinc(3.0 * 0.05))
    assert lift_spread == pytest.approx(
        expected, rel=0.03
    ), f"The 3 Hz wave's spread, {expected:.3f}, got {lift_spread:.3f}"


def test_the_averaging_first_takes_out_a_40_hz_line() -> None:
    """5 readings span two periods of 40 Hz: averaged to nothing."""
    t = np.arange(int(5.0 * 100)) / 100
    lift = 100.0 + 4.0 * np.sin(2 * np.pi * 40.0 * t)

    lift_spread, _, _ = _spreads(_raw(lift))

    assert lift_spread < 0.05, f"No 40 Hz left, got {lift_spread}"


def test_lift_and_drag_are_each_spread_on_their_own() -> None:
    """A steady lift, a swinging drag."""
    t = np.arange(int(5.0 * 100)) / 100
    drag = 30.0 + 2.0 * np.sin(2 * np.pi * 2.0 * t)

    lift_spread, drag_spread, _ = _spreads(_raw(np.full_like(t, -200.0), drag))

    assert lift_spread == pytest.approx(0.0, abs=1e-9), f"Got {lift_spread}"
    assert drag_spread == pytest.approx(
        2.0 / math.sqrt(2) * abs(np.sinc(2.0 * 0.05)), rel=0.03
    ), f"Got {drag_spread}"


def test_only_filter_warmup_and_missing_readings_are_excluded() -> None:
    """Both filters must fill; lost readings (NaN) are skipped."""
    lift = np.full(300, 7.0)
    lift[200] = math.nan

    _, _, counted = _spreads(_raw(lift))

    assert counted == 300 - (5 + 100 - 2) - 1, f"Got {counted}"


def test_no_counted_reading_has_no_spread() -> None:
    """Too few readings to fill both filters cannot yield a spread."""
    lift_spread, drag_spread, counted = _spreads(_raw(np.ones(50)))

    assert math.isnan(lift_spread), f"Got {lift_spread}"
    assert math.isnan(drag_spread), f"Got {drag_spread}"
    assert counted == 0, f"Got {counted}"


# --------------------------------------------------------------------- #
# One episode's scores
# --------------------------------------------------------------------- #
def test_an_episode_scores_its_raw_spreads_and_their_logs() -> None:
    """Lift's and drag's spreads from the raw log, and their logs."""
    scores = _scores(_SpreadEnv(_LIFT, _DRAG))

    assert scores["lift_spread_mn"] == pytest.approx(1.0), f"Got {scores}"
    assert scores["drag_spread_mn"] == pytest.approx(2.0), f"Got {scores}"
    assert scores["lift_log_spread"] == pytest.approx(0.0), f"Got {scores}"
    assert scores["drag_log_spread"] == pytest.approx(
        math.log(2.0)
    ), f"Got {scores}"


def test_the_raw_log_covers_the_whole_episode_without_prior_history() -> None:
    """Raw scoring starts at reset's episode timestamp and waits for closure."""
    readings = _Readings()
    scores = _scores(_SpreadEnv(_LIFT, _DRAG), readings=readings)
    assert readings.starts == [0.0], "Use the exact episode start"
    assert (
        scores["n_raw_readings"] == 100
    ), "Only filter initialization excludes readings"


def test_an_empty_episode_cannot_score_raw_readings() -> None:
    """An empty episode cannot be scored even if raw storage exists."""
    readings = _Readings()
    with pytest.raises(unsteady_search.IncompleteEpisodeError):
        _scores(_SpreadEnv([], []), readings=readings)
    assert (
        readings.starts == []
    ), "Do not consume raw storage for an empty episode"


def test_run_1s_spread_round_the_line_is_kept_beside() -> None:
    """The counted steps' spreads round their lines, for comparison."""
    scores = _scores(
        _SpreadEnv(_LIFT, _DRAG),
        readings=_Readings(lift_swing=3.0),
    )

    assert scores["lift_spread_mn"] == pytest.approx(3.0), f"Got {scores}"
    assert scores["lift_detrended_spread_mn"] == pytest.approx(
        1.0
    ), f"Got {scores}"
    assert scores["drag_detrended_spread_mn"] == pytest.approx(
        2.0
    ), f"Got {scores}"


def test_an_episode_also_scores_what_the_ld_analysis_does() -> None:
    """Means, spreads round the mean, lift over drag and the rewards."""
    env = _SpreadEnv(_LIFT, _DRAG)

    scores = _scores(env)

    steps = _episodes(_SpreadEnv(_LIFT, _DRAG))
    expected = episode_scores(*steps.measure(_pose(_POSE)))
    assert {k: scores[k] for k in expected} == pytest.approx(
        expected
    ), f"Got {scores}"
    assert scores["n_readings"] == 4, f"The 4 counted steps, got {scores}"


def test_a_reading_the_load_cell_lost_is_left_out_of_the_line() -> None:
    """The line and the spread go through the readings there are."""
    # Counted at k = 0, 1, 3, 4: the pattern is still off any line.
    lift = [5.0 + 1.0, 7.0 - 1.0, math.nan, 11.0 - 1.0, 13.0 + 1.0]
    drag = [3.0, 3.0, math.nan, 3.0, 3.0]

    scores = _scores(_SpreadEnv(lift, drag))

    assert scores["lift_detrended_spread_mn"] == pytest.approx(
        1.0
    ), f"Got {scores}"
    assert scores["n_readings"] == 4, f"Got {scores}"


# --------------------------------------------------------------------- #
# Leaving out an episode whose joints moved
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("error_deg", "kept"),
    [(0.0, True), (0.5, True), (-0.5, True), (0.6, False), (-2.0, False)],
)
def test_a_joint_off_its_pose_by_more_than_the_limit_leaves_it_out(
    error_deg: float, kept: bool
) -> None:
    """Off by more than reject_deg, either way: the logs go, the rest stays."""
    errors = [0.0, error_deg, 0.0, 0.0]
    env = _SpreadEnv(_LIFT, _DRAG, errors)

    scores = _scores(env, reject_deg=0.5)

    assert scores["joint_error_deg"] == pytest.approx(
        abs(error_deg)
    ), f"The largest error, got {scores}"
    logs = (scores["lift_log_spread"], scores["drag_log_spread"])
    assert all(math.isfinite(v) for v in logs) is kept, f"Got {scores}"
    assert scores["lift_spread_mn"] == pytest.approx(
        1.0
    ), f"The spreads are kept either way, got {scores}"


def test_a_joint_whose_angle_is_unknown_leaves_it_out() -> None:
    """A stale reading (NaN) could hide a joint that moved."""
    errors = [0.0, math.nan, 0.0, 0.0]
    env = _SpreadEnv(_LIFT, _DRAG, errors)

    scores = _scores(env)

    assert math.isnan(scores["joint_error_deg"]), f"Got {scores}"
    assert math.isnan(scores["lift_log_spread"]), f"Got {scores}"
    assert math.isnan(scores["drag_log_spread"]), f"Got {scores}"


def test_the_initial_joint_observation_is_judged() -> None:
    """An off-target joint at episode start must reject the measurement."""
    errors = [8.0, 0.0, 0.0, 0.0]
    env = _SpreadEnv(_LIFT, _DRAG, errors)

    scores = _scores(env)

    assert scores["joint_error_deg"] == pytest.approx(8.0), f"Got {scores}"
    assert math.isnan(scores["lift_log_spread"]), f"Got {scores}"


# --------------------------------------------------------------------- #
# The episode's joint angles
# --------------------------------------------------------------------- #
def test_samples_preserve_force_reward_and_joint_observations() -> None:
    """Use the shared episode samples for force and joint scoring."""
    env = _SpreadEnv(
        _LIFT,
        _DRAG,
        [0.1, 0.2, 0.3, 0.4],
    )
    samples = list(_episodes(env).samples(_pose(_POSE)))
    assert [
        sample.observation[_JOINTS][2] for sample in samples
    ] == pytest.approx(
        [_POSE[2] + e for e in (0.1, 0.2, 0.3, 0.4)]
    ), "Keep every measured joint angle"
    assert [
        sample.observation[_FORCES][0] for sample in samples
    ] == pytest.approx(_LIFT), "Keep force observations"
    assert [sample.reward for sample in samples] == [
        101.0,
        102.0,
        103.0,
        104.0,
    ], "Keep matching rewards"


def test_the_spread_search_needs_the_joints_watched() -> None:
    """Without the joints' angles, a moved joint could not be caught."""
    env = _SpreadEnv(_LIFT, _DRAG)

    with pytest.raises(ValueError, match="joints_topic"):
        SpreadEvaluator(
            _episodes(env, joints_topic=None),
            cast(Any, _Readings()),
            reject_deg=0.5,
            average_readings=1,
            window_readings=2,
        )


# --------------------------------------------------------------------- #
# The search, as the foil experiment's agent
# --------------------------------------------------------------------- #
_RANGE_DEG = 5.0


class _WaveEnv:
    """Episodes whose lift swings more the further the pose is from neutral.

    On an episode's n-th step, lift is 20 + w (-1)^n, w being 1 plus the
    sent angles' absolute sum over 10, and drag 4 + 0.1 (-1)^n; the reward
    is their ratio. The joints sit at the sent pose, except joint 3, off by
    ``moved_deg`` throughout episode ``moved_episode``. Each episode is
    ``episode_steps`` steps, then the step that ends it; after
    ``episodes`` episodes, a reset finds the run over. Every episode's
    actions and forces are kept.
    """

    def __init__(
        self,
        episode_steps: int,
        episodes: int,
        moved_episode: int | None = None,
        moved_deg: float = 2.0,
    ) -> None:
        self.episode_steps = episode_steps
        self.episodes = episodes
        self.moved_episode = moved_episode
        self.moved_deg = moved_deg
        self.actions: list[list[np.ndarray]] = []
        self.forces: list[list[tuple[float, float]]] = []
        self.closed = False

    def reset(
        self, *, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if len(self.actions) == self.episodes:
            raise FlowGamesRunDoneError("The run is over.")
        self.actions.append([])
        self.forces.append([])
        assert options is not None, "Reset must supply the candidate"
        obs, reward, *_ = self.step(
            {
                _ACTION: np.asarray(
                    options["reset_steps"][0][0][1].data["values"]
                )
            }
        )
        return obs, {
            "reward": reward,
            "episode_started_s": 0.0,
            "episode_elapsed_s": 0.0,
        }

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        sent = np.asarray(action[_ACTION], dtype=float)
        self.actions[-1].append(sent)
        n = len(self.actions[-1])
        angles = sent * _RANGE_DEG
        swing = 1.0 + float(np.abs(angles).sum()) / 10.0
        lift = 20.0 + swing * (-1.0) ** n
        drag = 4.0 + 0.1 * (-1.0) ** n
        self.forces[-1].append((lift, drag))
        joints = angles.copy()
        if len(self.actions) - 1 == self.moved_episode:
            joints[2] += self.moved_deg
        observation = {_FORCES: np.array([lift, drag]), _JOINTS: joints}
        ended = n > self.episode_steps
        return (
            observation,
            lift / drag,
            False,
            ended,
            {"episode_elapsed_s": (n - 1) / 30.0},
        )

    def finish_run(self) -> None:
        self.finished = True

    def close(self) -> None:
        self.closed = True


class _WaveReadings:
    """The raw log of a _WaveEnv: each step's forces, one reading each.

    Each episode contains all forces except the terminal duplicate.
    """

    def __init__(self, env: _WaveEnv) -> None:
        self.env = env

    def episode(self, start_s: float) -> np.ndarray:
        rows = [
            (i / 30, lift, drag)
            for i, (lift, drag) in enumerate(self.env.forces[-1][:-1])
        ]
        return np.array(rows, dtype=float).reshape(-1, 3)


def _launch(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: _WaveEnv,
    *,
    budget: int,
    init_size: int,
) -> Path:
    """Run the search on the fake environment; its run folder.

    Each reading is spread over 2 in a row, so an episode's spread is its
    lift's swing.
    """
    run = tmp_path / "run"
    config = build_unsteady_search_agent_config(
        reject_deg=0.5,
        foil_config=load_shared_config(
            "kstx06plus", overrides={"max_angle_deg": _RANGE_DEG}
        ),
        obs_polling_freq=30.0,
        artifacts_dir=str(run),
        log_path=str(run / "log.jsonl"),
        average_readings=1,
        window_readings=2,
        beacon={
            "budget": budget,
            "init_size": init_size,
            "seed": 0,
            "candidate_pool_size": 100,
            "gp_n_iter": 5,
        },
    )
    monkeypatch.setattr(unsteady_search, "make_env", lambda *args: env)
    opened: list[str] = []

    def readings(path: str, fields: list[str], **kwargs: Any) -> _WaveReadings:
        opened.append(str(path))
        return _WaveReadings(env)

    monkeypatch.setattr(unsteady_search, "RecordedReadings", readings)
    # The fake environment ignores both configs.
    scope = "flowgames.experiments.open_loop_optimization"
    handler = f"test-unsteady:{run}"
    gg.attach(gg.LocalStorageHandler(run, name=handler), scopes=[scope])
    try:
        unsteady_search.launch_unsteady_search_agent(
            config,
            agents_config=cast(Any, None),
            network_config=cast(Any, None),
        )
    finally:
        gg.detach(handler, scope)
        gg.finish()
    assert opened in (
        [],
        [str(run / "log.jsonl")],
    ), f"The search reads the run's raw log, got {opened}"
    return run


@pytest.fixture
def report_logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Capture scalar progress metrics emitted by the agent."""
    logger = MagicMock()
    monkeypatch.setattr(unsteady_search.unsteady, "logger", logger)
    return logger


def _sent_pose(episode: list[np.ndarray]) -> list[float]:
    """The one pose an episode held, in degrees."""
    (pose,) = {tuple(np.round(a * _RANGE_DEG, 6)) for a in episode}
    return list(pose)


def test_the_search_starts_blind_and_measures_each_pose_in_an_episode(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report_logger: MagicMock
) -> None:
    """2 random poses, then 2 picks by lift's spread; each its own episode.

    The search's progress and figures are drawn in the run's folder, and
    the run is left to end.
    """
    env = _WaveEnv(episode_steps=6, episodes=4)

    run = _launch(monkeypatch, tmp_path, env, budget=4, init_size=2)

    trials = foil_config.read_trials(run)
    assert [t.extra["acquisition_mode"] for t in trials] == [
        "init",
        "init",
        "lift_spread",
        "lift_spread",
    ], f"2 random poses, then 2 for lift's spread: {trials}"
    for trial, episode in zip(trials, env.actions, strict=True):
        assert _sent_pose(episode) == pytest.approx(
            list(trial.params.values())
        ), f"Each pose held for its episode, {trial.trial_id}"
        assert (
            trial.scores["n_readings"] == 6
        ), "Score every episode observation"
        assert math.isfinite(
            trial.scores["lift_log_spread"]
        ), f"Modelled: {trial.scores}"
    assert (
        len(
            [
                call
                for call in report_logger.scalar.call_args_list
                if call.args[0] == "spread/modelled"
            ]
        )
        == 4
    ), "Log every episode"
    assert env.closed, "The agent closes its environment once the run is over"


def test_an_episode_whose_joint_moved_is_recorded_but_left_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report_logger: MagicMock
) -> None:
    """Joint 3 2 deg off in the first: kept and marked; the search goes on."""
    env = _WaveEnv(episode_steps=6, episodes=4, moved_episode=0)

    run = _launch(monkeypatch, tmp_path, env, budget=4, init_size=3)

    trials = foil_config.read_trials(run)
    assert len(trials) == 4, f"Every episode recorded, got {len(trials)}"
    first = trials[0].scores
    assert first["joint_error_deg"] == pytest.approx(2.0), f"Got {first}"
    assert math.isnan(first["lift_log_spread"]), f"Left out: {first}"
    assert math.isfinite(first["lift_spread_mn"]), f"Its spread kept: {first}"
    modelled = [
        call.args[1]
        for call in report_logger.scalar.call_args_list
        if call.args[0] == "spread/modelled"
    ]
    assert modelled == [0, 1, 1, 1], f"Marked: {modelled}"


def test_a_run_over_during_the_search_keeps_its_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report_logger: MagicMock
) -> None:
    """3 of 4 episodes measured: kept and reported."""
    env = _WaveEnv(episode_steps=6, episodes=3)

    run = _launch(monkeypatch, tmp_path, env, budget=4, init_size=2)

    assert len(foil_config.read_trials(run)) == 3, "The 3 measured kept"
    assert (
        len(
            [
                call
                for call in report_logger.scalar.call_args_list
                if call.args[0] == "spread/modelled"
            ]
        )
        == 3
    ), "Log completed episodes"
    assert env.closed, "The agent closes its environment"


def test_the_search_finishes_without_extra_episodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The agent signals completion without consuming extra episodes."""
    env = _WaveEnv(episode_steps=6, episodes=5)

    _launch(monkeypatch, tmp_path, env, budget=3, init_size=2)

    assert len(env.actions) == 3, "Only requested episodes run"
    assert env.finished, "The agent signals completion"
    assert env.closed, "The agent closes its environment once the run is over"


def test_a_run_over_before_its_first_episode_leaves_no_report(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, report_logger: MagicMock
) -> None:
    """Nothing measured, nothing to report; the environment is closed."""
    env = _WaveEnv(episode_steps=6, episodes=0)

    _launch(monkeypatch, tmp_path, env, budget=4, init_size=2)

    assert not report_logger.scalar.called, "No episode, no report"
    assert env.closed, "The agent closes its environment"


@pytest.mark.parametrize("interval", [0.01, 0.4])
def test_partial_filter_windows_do_not_contribute(interval: float) -> None:
    """Scoring waits for both filters, independently of the reading rate."""
    rows = np.column_stack(
        [np.arange(8) * interval, np.arange(8), np.arange(8)]
    )
    lift, drag, count = running_spreads(
        rows, average_readings=3, window_readings=4
    )
    assert count == 3, "Both windows are full only after five earlier readings"
    expected = np.std([1.0, 2.0, 3.0, 4.0])
    assert (lift, drag) == pytest.approx(
        (expected, expected)
    ), "Only complete moving windows are scored"


def test_detrending_repeated_timestamps_uses_constant_fit() -> None:
    """A constant time coordinate does not cause a singular linear fit."""
    values = np.array([1.0, 2.0, 4.0])
    assert detrended_spread(np.zeros(3), values) == pytest.approx(
        np.std(values)
    ), "Constant fit leaves ordinary variation"
