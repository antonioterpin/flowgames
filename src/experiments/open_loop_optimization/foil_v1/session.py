"""BEACON agent for foil control, with one fixed pose per episode.

The standard environment runs on simulation or hardware. BEACON proposes
joint angles; an open-loop policy holds them through settling and measurement.
Completed trials are logged before the next proposal is selected.
"""

from __future__ import annotations

import json
import signal
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.boundary import (
    write_boundary_report,
)
from experiments.open_loop_optimization.shared.episode import (
    EpisodeEvaluator,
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
from flowgames.loadcell.raw_log import RawReadings

logger = gg.get_logger(
    "flowgames.experiments.open_loop_optimization.beacon",
    scope="flowgames.experiments.open_loop_optimization",
)

__all__ = ["launch_beacon_agent", "pose_evaluator"]


class PoseEvaluator:
    """Measure foil forces through the shared episode lifecycle."""

    def __init__(
        self,
        env: Any,
        *,
        action_topic: str,
        forces_topic: str,
        settle_steps: int,
        window_steps: int,
        max_angle_deg: Sequence[float] | np.ndarray | None = None,
        neutral_steps: int = 0,
        readings: RawReadings | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Configure a pose's settling, measurement and optional neutral rest.

        Args:
            env: Standard experiment environment.
            action_topic: Topic accepting normalized joint angles.
            forces_topic: Observation topic carrying lift and drag in mN.
            settle_steps: Steps before the measurement window.
            window_steps: Measurement duration in observation steps.
            max_angle_deg: Per-joint scales from the actuator configuration.
            neutral_steps: Neutral rest steps configured at the episode end.
            readings: Raw load-cell log; otherwise use force observations.
            clock: Monotonic clock shared with the raw log.
        """
        scales = np.asarray(
            campaign.load_foil_config().max_angle_deg
            if max_angle_deg is None
            else max_angle_deg
        )

        def policy(params: Params, step: int) -> dict[str, Any]:
            angles = np.array([float(params[j]) for j in campaign.JOINTS])
            if neutral_steps and step >= settle_steps + window_steps:
                angles = np.zeros_like(angles)
            return {action_topic: (angles / scales).astype(np.float32)}

        self._episode = EpisodeEvaluator(
            env,
            policy=policy,
            summarize=lambda _: {},
            settle_steps=settle_steps,
            window_steps=window_steps,
            clock=clock,
        )
        self._readings = readings
        self._forces_topic = forces_topic

    def measure(self, params: Params) -> np.ndarray:
        """Return (elapsed seconds, lift, drag) rows from one episode.

        Args:
            params: Joint angles in degrees.

        Returns:
            Every raw reading in the measurement window, or the received
            force observations when no raw log is configured. NaNs remain.
        """
        window = self._episode.measure(params)
        if self._readings is not None:
            return self._readings.window(window.start_s, window.end_s)
        return np.array(
            [
                [timestamp - window.start_s, *obs[self._forces_topic]]
                for timestamp, obs in zip(
                    window.timestamps, window.observations, strict=True
                )
            ]
        )

    def __call__(self, params: Params) -> TeamScores:
        """Return force means, population deviations and valid reading count.

        Args:
            params: Joint angles in degrees.

        Returns:
            Named scores; NaN force statistics when no valid readings exist.
        """
        forces = self.measure(params)[:, 1:]
        forces = forces[np.isfinite(forces).all(axis=1)]
        mean = forces.mean(axis=0) if len(forces) else np.full(2, np.nan)
        std = forces.std(axis=0) if len(forces) else np.full(2, np.nan)
        return {
            "lift_mn": float(mean[0]),
            "drag_mn": float(mean[1]),
            "lift_std_mn": float(std[0]),
            "drag_std_mn": float(std[1]),
            "n_readings": len(forces),
        }


pose_evaluator = PoseEvaluator


def launch_beacon_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run a BEACON search as the foil experiment agent.

    Args:
        config: BEACON's agent config: ``env_wrapper_config``,
            ``settle_steps``, ``window_steps``, ``forces_topic``,
            ``foil``, ``artifacts_dir`` and ``beacon``, the
            settings passed on to BEACON.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    artifacts_dir = Path(config["artifacts_dir"])
    foil = ActuatorConfigKstx06Plus.from_config(config["foil"])
    settings = campaign.beacon_config(
        artifacts_dir, foil=foil, **config["beacon"]
    )
    solver = SOLVERS["beacon"](
        settings,
        admissible=partial(tip_within_limit, wall_limit_mm=foil.wall_limit_mm),
    )

    env = make_env(env_wrapper_config, agents_config, network_config)
    try:
        evaluator = pose_evaluator(
            env,
            action_topic=action_topic,
            forces_topic=config["forces_topic"],
            settle_steps=int(config["settle_steps"]),
            window_steps=int(config["window_steps"]),
            max_angle_deg=np.asarray(foil.max_angle_deg),
            readings=(
                RawReadings(config["raw_log_path"])
                if config.get("raw_log_path") is not None
                else None
            ),
        )
        try:
            solver.run(evaluator)
        except (
            IncompleteEpisodeError,
            FlowGamesRunDoneError,
            TimeoutError,
        ) as error:
            logger.warning(
                "Run ended before the search completed. "
                f"Completed evaluations have been saved. {error}"
            )
        _report(artifacts_dir, settings.init_size)
    finally:
        try:
            env.finish_run()
        finally:
            env.close()


def _report(artifacts_dir: Path, start_size: int) -> None:
    """Write a boundary report when enough valid measurements are available.

    Args:
        artifacts_dir: Output directory containing ``trials.jsonl``.
        start_size: Number of initial Latin-hypercube evaluations.
    """
    log = artifacts_dir / "trials.jsonl"
    trials = [
        Trial(**json.loads(line))
        for line in (log.read_text().splitlines() if log.exists() else [])
    ]
    try:
        write_boundary_report(
            trials=trials,
            outputs=list(campaign.OUTPUTS),
            out_dir=artifacts_dir,
            start_size=start_size,
        )
    except ValueError as error:
        logger.warning(
            f"Boundary report unavailable for {len(trials)} trials: {error}"
        )
