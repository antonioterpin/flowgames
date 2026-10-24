"""BEACON's session on the foil: one pose at a time, in a running experiment.

BEACON runs as the foil experiment's agent (``agent=beacon``), so the
run's devices and start-up order are the experiment's: the load cell
tares with the flow off, then the propellers start and the flow
settles. The whole campaign is one episode. For each pose BEACON picks,
the agent holds the pose's targets for ``settle_steps``, then averages
the load cell's forces over ``window_steps``; while BEACON picks the
next pose, the foil holds the last, and the flow keeps running.

The campaign writes ``trials.jsonl`` as it goes and ends with the
boundary of what it measured; then the agent takes the episode's spare
step and exits once the run is over. A run the environment ends early
keeps the poses already measured.
"""

from __future__ import annotations

import json
import signal
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np
from tinyros import TinyNetworkConfig

from experiments.open_loop_optimization.foil_v1 import campaign
from experiments.open_loop_optimization.shared.boundary import (
    write_boundary_report,
)
from experiments.open_loop_optimization.shared.solvers.base import (
    Params,
    TeamScores,
    Trial,
)
from experiments.open_loop_optimization.shared.solvers.beacon import (
    BeaconSolver,
)
from flowgames.actuation.hw.kstx06plus.config import JOINT_ANGLE_LIMIT_DEG
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env

logger = gg.get_logger(
    "flowgames.experiments.open_loop_optimization.beacon",
    scope="flowgames.experiments.open_loop_optimization.beacon",
)

__all__ = [
    "PoseEvaluator",
    "RunOverError",
    "launch_beacon_agent",
    "pose_evaluator",
]


class RunOverError(Exception):
    """The environment ended the run before the campaign was done."""


class PoseEvaluator:
    """Measures one pose: hold its targets, settle, average the forces."""

    def __init__(
        self,
        env: Any,
        *,
        action_topic: str,
        forces_topic: str,
        settle_steps: int,
        window_steps: int,
    ) -> None:
        """Measures through ``env``, the agent's view of the environment.

        Args:
            env: The environment, as ``make_env`` builds it.
            action_topic: The topic the joint targets are sent on.
            forces_topic: The observed topic carrying ``[lift, drag]``.
            settle_steps: Steps a pose is held before it is measured.
            window_steps: Steps its forces are averaged over.
        """
        self.env = env
        self.action_topic = action_topic
        self.forces_topic = forces_topic
        self.settle_steps = settle_steps
        self.window_steps = window_steps
        self.action = np.zeros(len(campaign.JOINTS), dtype=np.float32)

    def __call__(self, params: Params) -> TeamScores:
        """The pose's lift and drag: the window's means and spreads, mN.

        Args:
            params: The pose, ``{joint: angle}`` in geometric degrees.

        Returns:
            ``lift_mn``, ``drag_mn``, ``lift_std_mn`` and ``drag_std_mn``.

        Raises:
            RunOverError: If the episode ends before the pose is measured.
        """
        angles = np.array([float(params[j]) for j in campaign.JOINTS])
        # The joints take each target as a fraction of their ceiling.
        self.action = (angles / JOINT_ANGLE_LIMIT_DEG).astype(np.float32)
        for _ in range(self.settle_steps):
            self._step()
        forces = np.array([self._step() for _ in range(self.window_steps)])
        return {
            "lift_mn": float(forces[:, 0].mean()),
            "drag_mn": float(forces[:, 1].mean()),
            "lift_std_mn": float(forces[:, 0].std()),
            "drag_std_mn": float(forces[:, 1].std()),
        }

    def hold(self) -> bool:
        """One step holding the last pose.

        Returns:
            Whether the episode has ended.
        """
        _, _, terminated, truncated, _ = self.env.step(
            {self.action_topic: self.action.copy()}
        )
        return bool(terminated or truncated)

    def _step(self) -> np.ndarray:
        """One step holding the pose; the observed ``[lift, drag]``.

        Raises:
            RunOverError: If the step ends the episode.
        """
        observation, _, terminated, truncated, _ = self.env.step(
            {self.action_topic: self.action.copy()}
        )
        if terminated or truncated:
            raise RunOverError(
                "The episode ended before the pose was measured."
            )
        return np.asarray(observation[self.forces_topic], dtype=np.float64)


def pose_evaluator(
    env: Any,
    *,
    action_topic: str,
    forces_topic: str,
    settle_steps: int,
    window_steps: int,
) -> PoseEvaluator:
    """An evaluator that measures each pose through ``env``.

    Args:
        env: The environment, as ``make_env`` builds it.
        action_topic: The topic the joint targets are sent on.
        forces_topic: The observed topic carrying ``[lift, drag]``.
        settle_steps: Steps a pose is held before it is measured.
        window_steps: Steps its forces are averaged over.

    Returns:
        The evaluator.
    """
    return PoseEvaluator(
        env,
        action_topic=action_topic,
        forces_topic=forces_topic,
        settle_steps=settle_steps,
        window_steps=window_steps,
    )


def launch_beacon_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run one BEACON campaign as the foil experiment's agent.

    Args:
        config: BEACON's agent config: ``env_wrapper_config``,
            ``settle_steps``, ``window_steps``, ``forces_topic``,
            ``wall_limit_mm``, ``artifacts_dir`` and ``beacon``, the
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
    settings = campaign.beacon_config(artifacts_dir, **config["beacon"])
    solver = BeaconSolver(
        settings,
        admissible=campaign.trailing_edge_clear(float(config["wall_limit_mm"])),
    )

    env = make_env(env_wrapper_config, agents_config, network_config)
    try:
        env.reset()
        evaluator = pose_evaluator(
            env,
            action_topic=action_topic,
            forces_topic=config["forces_topic"],
            settle_steps=int(config["settle_steps"]),
            window_steps=int(config["window_steps"]),
        )
        try:
            solver.run(campaign.reporting(evaluator, settings.budget))
            ended = False
        except RunOverError:
            logger.warning(
                "The run ended before the campaign did; the poses measured "
                "are kept."
            )
            ended = True
        _report(artifacts_dir, settings.init_size)
        while not ended:
            ended = evaluator.hold()
        env.reset()
    except FlowGamesRunDoneError:
        logger.info("BEACON's run is over.")
    finally:
        env.close()


def _report(artifacts_dir: Path, start_size: int) -> None:
    """Draws the boundary of the trials measured so far, if it can.

    Args:
        artifacts_dir: The campaign's folder, holding ``trials.jsonl``.
        start_size: How many trials made the campaign's start.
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
        logger.warning(f"No boundary drawn for {len(trials)} trials: {error}")
