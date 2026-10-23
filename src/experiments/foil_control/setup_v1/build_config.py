"""Environment configuration factory for foil_control (setup_v1).

Builds the env config: the devices' command topics, the reset before every
episode, and the run's identity and length.

The reset brings every joint home, to 0 deg in position mode, waiting
until each has landed, and sends each propeller its speed in the same
stage; then the environment waits ``reset_settle_s`` for the flow and the
forces to settle. The first reset comes only once every device is ready,
the load cell's startup tare included, so the flow starts after the tare;
later resets send the same speeds, so the flow keeps running. The load
cell is not tared again: it keeps its zero.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from flowgames.actuation.hw.kstx06plus.config import FOIL_JOINT_NODES
from flowgames.environment.types import FlowGamesCmd


@dataclass(frozen=True)
class Propellers:
    """The propellers that drive the flow, and the speeds they hold.

    Attributes:
        ids: Their CAN IDs.
        max_rpm: Each one's speed in RPM, unsigned: its full scale.
        baseline: Each one's command in [-1, 1], the sign of its speed:
            times its full scale, its signed speed.
    """

    ids: tuple[int, ...]
    max_rpm: tuple[float, ...]
    baseline: tuple[float, ...]


def build_propellers(
    prop_ids: Sequence[int], prop_speeds_rpm: Sequence[float]
) -> Propellers:
    """Split each propeller's signed speed into full scale and command.

    Args:
        prop_ids: The propellers' CAN IDs.
        prop_speeds_rpm: Each one's signed speed in RPM, in ``prop_ids``'
            order: positive is forward, negative reverse.

    Returns:
        The propellers, with the command the reset sends each.

    Raises:
        ValueError: If there is no propeller, the two lists differ in
            length, an ID repeats, or a speed is zero or not finite.
    """
    ids = tuple(int(prop_id) for prop_id in prop_ids)
    speeds = tuple(float(speed) for speed in prop_speeds_rpm)
    if not ids:
        raise ValueError("The flow needs at least one propeller ID.")
    if len(speeds) != len(ids):
        raise ValueError(
            f"Give one speed per propeller: {len(ids)} IDs {list(ids)}, "
            f"{len(speeds)} speeds {list(speeds)}."
        )
    if len(set(ids)) != len(ids):
        raise ValueError(f"Propeller IDs must not repeat, got {list(ids)}.")
    if not all(math.isfinite(speed) and speed != 0.0 for speed in speeds):
        raise ValueError(
            "Every propeller needs a finite, non-zero speed in RPM, got "
            f"{list(speeds)}."
        )
    return Propellers(
        ids=ids,
        max_rpm=tuple(abs(speed) for speed in speeds),
        baseline=tuple(math.copysign(1.0, speed) for speed in speeds),
    )


def build_env_config(
    *,
    training_run_name: str,
    max_episodes: int,
    max_steps_per_episode: int,
    reset_settle_s: float,
    experiment_name: str,
    propellers: Propellers,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for foil_control.

    Args:
        training_run_name: Name identifying this training run.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Seconds the reset waits, once every joint is home
            and the propellers have their speeds, for the flow and the
            forces to settle.
        experiment_name: Name of the experiment.
        propellers: The propellers that drive the flow.

    Returns:
        The env config dict with ``reset_spec``, command topics, and run
        metadata for :class:`FlowGamesEnvironment`.
    """
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.FOIL: Topics.FOIL_CMD,
            Nodes.LOADCELL: Topics.LOADCELL_CMD,
            Nodes.PROPELLERS: Topics.PROPELLERS_CMD,
        },
        "reset_spec": [
            [
                (
                    Nodes.FOIL,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "position",
                            "values": [0.0] * len(FOIL_JOINT_NODES),
                            "wait": True,
                        },
                    ),
                ),
                (
                    Nodes.PROPELLERS,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": list(propellers.baseline),
                            "wait": False,
                        },
                    ),
                ),
            ],
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="sleep",
                        data={"duration": reset_settle_s},
                    ),
                ),
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }
