"""Search foil poses for large measured force fluctuations.

The objective averages rolling standard deviations of smoothed raw forces.
Filter sizes are specified in readings. Joint tracking errors exclude a trial
from model fitting while retaining its diagnostics and episode reward.
"""

from __future__ import annotations

import signal
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from experiments.foil_control.setup_v1.ldmax_analysis import (
    EpisodeEvaluator,
    episode_scores,
)
from experiments.open_loop_optimization.foil_v1 import (
    config as foil_config,
)
from experiments.open_loop_optimization.foil_v1 import (
    unsteady,
)
from experiments.open_loop_optimization.foil_v1.config import JOINTS
from experiments.open_loop_optimization.shared.episode import (
    IncompleteEpisodeError,
)
from experiments.open_loop_optimization.shared.solvers import SOLVERS
from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
    Trial,
)
from flowgames.actuation.hw.kstx06plus.config import ActuatorConfigKstx06Plus
from flowgames.actuation.shared.kstx06plus import tip_within_limit
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.filters import StdFilter
from flowgames.recordings import RecordedReadings

if TYPE_CHECKING:
    from experiments.open_loop_optimization.shared.solvers.beacon import (
        BeaconSolver,
    )

logger = gg.get_logger(
    "flowgames.experiments.foil_control.unsteady_search",
    scope="flowgames.experiments.foil_control.unsteady_search",
)

__all__ = [
    "SpreadEvaluator",
    "detrended_spread",
    "joint_error",
    "launch_unsteady_search_agent",
    "running_spreads",
    "spread_scores",
]

# Fewer points than this always fit a line: they have no spread round it.
_MIN_POINTS = 3


def detrended_spread(times: np.ndarray, values: np.ndarray) -> float:
    """The values' spread round their straight line through time.

    The line is the least-squares one; the spread is the population
    standard deviation of what is left.

    Args:
        times: When each value was read, s.
        values: The values.

    Returns:
        The spread, in the values' unit; NaN with fewer than 3 values.
    """
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if (
        len(values) < _MIN_POINTS
        or not np.isfinite(times).all()
        or not np.isfinite(values).all()
    ):
        return np.nan
    if np.ptp(times) == 0:
        return float(np.std(values))
    slope, offset = np.polyfit(times - times[0], values, 1)
    return float(np.std(values - (slope * (times - times[0]) + offset)))


def running_spreads(
    rows: np.ndarray,
    *,
    average_readings: int,
    window_readings: int,
) -> tuple[float, float, int]:
    """Lift's and drag's running spreads, averaged over the counted readings.

    Each moving average contains ``average_readings`` samples, including
    the current reading. Its standard deviation uses
    the last ``window_readings`` averages (``StdFilter``); the
    spreads are averaged once both filters are full. A reading the load
    cell lost (NaN) is skipped.

    Args:
        rows: The raw log's readings, rows of (time, lift, drag), in order.
        average_readings: Samples per moving average, including the current one.
        window_readings: How many of those each spread is taken over.

    Returns:
        Lift's and drag's averaged spreads, in their unit, and how many
        readings were counted; NaN spreads when none was.
    """
    rows = np.asarray(rows, dtype=np.float64).reshape(-1, 3)
    rows = rows[np.isfinite(rows).all(axis=1)]
    average = gg.filters.AverageFilter(average_readings)
    spread = StdFilter(window_readings)
    spreads = np.array([spread(average(row[1:])) for row in rows]).reshape(
        -1, 2
    )
    # Both filters must be full before a reading contributes to the score.
    ready_after = average_readings + window_readings - 2
    counted = np.arange(len(rows)) >= ready_after
    if not counted.any():
        return np.nan, np.nan, 0
    lift, drag = spreads[counted].mean(axis=0)
    return float(lift), float(drag), int(counted.sum())


def joint_error(joint_angles: np.ndarray, pose_deg: Sequence[float]) -> float:
    """The furthest any joint was from its pose at any step, deg.

    Args:
        joint_angles: The joints' measured angles at each step, deg.
        pose_deg: The pose they were sent, deg.

    Returns:
        The error; NaN if any angle was unknown or there was no step.
    """
    angles = np.asarray(joint_angles, dtype=float)
    if not len(angles):
        return np.nan
    return float(np.max(np.abs(angles - np.asarray(pose_deg, dtype=float))))


def spread_scores(
    forces: np.ndarray,
    rewards: np.ndarray,
    joint_angles: np.ndarray,
    raw: np.ndarray,
    pose_deg: Sequence[float],
    reject_deg: float,
    *,
    average_readings: int,
    window_readings: int,
) -> TeamScores:
    """An episode's scores, from all raw readings and observations.

    Args:
        forces: Timed lift and drag observations from the whole episode.
        rewards: Reward at each measured step.
        joint_angles: Measured joint angles at each step.
        raw: Raw readings from this episode, with episode-relative timestamps.
        pose_deg: The pose it held, deg.
        reject_deg: How far a joint may be from its pose before the
            episode is left out of the model, deg.
        average_readings: Samples per moving average, including the current one.
        window_readings: How many of those each spread is taken over.

    Returns:
        The L/D analysis's scores, the running spreads and their logs (NaN
        when the episode is left out), ``n_raw_readings``, the counted
        steps' spreads round their lines and ``joint_error_deg``.
    """
    lift, drag, counted = running_spreads(
        raw,
        average_readings=average_readings,
        window_readings=window_readings,
    )
    good = forces[np.isfinite(forces[:, 1:]).all(axis=1)]
    error = joint_error(joint_angles, pose_deg)
    held = np.isfinite(error) and error <= reject_deg
    return {
        **episode_scores(forces, rewards),
        "lift_spread_mn": lift,
        "drag_spread_mn": drag,
        "lift_log_spread": _log(lift) if held else np.nan,
        "drag_log_spread": _log(drag) if held else np.nan,
        "n_raw_readings": counted,
        "lift_detrended_spread_mn": detrended_spread(good[:, 0], good[:, 1]),
        "drag_detrended_spread_mn": detrended_spread(good[:, 0], good[:, 2]),
        "joint_error_deg": error,
    }


def _log(spread: float) -> float:
    """A spread's natural log: minus infinity for 0, NaN for NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.log(spread))


class SpreadEvaluator:
    """Measures one pose in one episode and scores it by its spreads."""

    def __init__(
        self,
        episodes: EpisodeEvaluator,
        readings: RecordedReadings,
        *,
        reject_deg: float,
        average_readings: int,
        window_readings: int,
    ) -> None:
        """Measures with ``episodes``, which must watch the joints.

        Args:
            episodes: Episode evaluator with joint observations and
                environment timestamps matching the raw log.
            readings: The load cell's raw log, read as it grows.
            reject_deg: How far a joint may be from its pose before the
                episode is left out of the model, deg.
            average_readings: How many readings each is averaged with
                first.
            window_readings: How many of those each spread is taken over.

        Raises:
            ValueError: If ``episodes`` watches no joints.
        """
        if episodes.joints_topic is None:
            raise ValueError(
                "The unsteady search needs the joints' angles: give the "
                "episode evaluator a joints_topic."
            )
        self.joints_topic = episodes.joints_topic
        self.episodes = episodes
        self.readings = readings
        self.reject_deg = reject_deg
        self.average_readings = average_readings
        self.window_readings = window_readings

    def __call__(self, params: Params) -> TeamScores:
        """The pose's scores over its episode's counted steps.

        Args:
            params: The pose, ``{joint: angle}`` in geometric degrees.

        Returns:
            :func:`spread_scores`' scores.

        Raises:
            FlowGamesRunDoneError: If the run is over.
        """
        samples = self.episodes.samples(params)
        forces = np.asarray(
            [
                (
                    sample.info["episode_elapsed_s"],
                    *sample.observation[self.episodes.forces_topic],
                )
                for sample in samples
            ],
            dtype=float,
        ).reshape(-1, 3)
        rewards = np.asarray([sample.reward for sample in samples])
        joint_angles = np.asarray(
            [sample.observation[self.joints_topic] for sample in samples],
            dtype=float,
        ).reshape(-1, len(JOINTS))
        pose = [float(params[j]) for j in JOINTS]
        raw = self.readings.episode(samples[0].info["episode_started_s"])
        return spread_scores(
            forces,
            rewards,
            joint_angles,
            raw,
            pose,
            self.reject_deg,
            average_readings=self.average_readings,
            window_readings=self.window_readings,
        )


# --------------------------------------------------------------------- #
# The search, as the foil experiment's agent
# --------------------------------------------------------------------- #
def launch_unsteady_search_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run the fluctuation objective through the standard experiment agent.

    Args:
        config: Resolved actuator, measurement and solver settings.
        agents_config: Agent observations and rewards.
        network_config: Experiment network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    artifacts_dir = Path(config["artifacts_dir"])
    foil = ActuatorConfigKstx06Plus.from_config(config["foil"])
    settings = foil_config.beacon_config(
        artifacts_dir,
        foil=foil,
        outputs=foil_config.SPREAD_OUTPUTS,
        **config["beacon"],
    )
    solver = cast(
        "BeaconSolver",
        SOLVERS["beacon"](
            settings,
            admissible=partial(
                tip_within_limit, wall_limit_mm=foil.wall_limit_mm
            ),
            objective=foil_config.OBJECTIVES[unsteady.OBJECTIVE],
            objective_name=unsteady.OBJECTIVE,
        ),
    )

    env = make_env(env_wrapper_config, agents_config, network_config)
    try:
        episodes = EpisodeEvaluator(
            env,
            action_topic=action_topic,
            actuator_node=config["actuator_node"],
            forces_topic=config["forces_topic"],
            max_angle_deg=cast(tuple[float, ...], foil.max_angle_deg),
            joints_topic=config["joints_topic"],
        )
        evaluator = SpreadEvaluator(
            episodes,
            RecordedReadings(
                config["log_path"],
                ["loadcell/raw_forces_mn_0", "loadcell/raw_forces_mn_1"],
                completion_key="loadcell/episode_end_s",
            ),
            reject_deg=float(config["reject_deg"]),
            average_readings=int(config["average_readings"]),
            window_readings=int(config["window_readings"]),
        )
        try:
            solver.run(evaluator)
        finally:
            _report_search(artifacts_dir, solver.trials)
    except (
        FlowGamesRunDoneError,
        IncompleteEpisodeError,
        TimeoutError,
    ) as error:
        logger.warning(
            f"Search interrupted; completed trials are saved. {error}"
        )
    finally:
        try:
            env.finish_run()
        finally:
            env.close()


def _report_search(artifacts_dir: Path, trials: Sequence[Trial]) -> None:
    """Write progress from completed episodes.

    Args:
        artifacts_dir: The search's output folder.
        trials: Completed measurements from this search.
    """
    if not trials:
        return
    unsteady.log_report(trials)
    logger.info(unsteady.describe(trials, artifacts_dir))
