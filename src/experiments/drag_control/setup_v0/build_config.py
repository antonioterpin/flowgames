"""Environment configuration factory for drag_control (setup_v0).

Setup v0 has a fixed hardware layout (3 Apisqueen propellers on one node
plus a single Maxon EPOS2 cylinder motor on another), so there is no
dynamic ``MotorLayout`` to resolve--just a single
:func:`build_env_config` used by both PPO and Dreamer runs.
"""

from __future__ import annotations

import functools
from typing import Any

from experiments.drag_control.setup_v0.configs.network import Nodes, Topics
from experiments.shared.data_collection import collect_torque_reference
from flowgames.environment.types import FlowGamesCmd

TORQUE_REFERENCE_KEY: str = "torque_reference"
PROP_BASELINE: float = 0.23
RESET_ENV_SLEEP_S: float = 60.0
MAX_STEPS_PER_EPISODE: int = 1800  # 60s * 30Hz


def build_env_config(
    *,
    training_run_name: str,
    max_episodes: int,
    experiment_name: str,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for drag_control.

    Args:
        training_run_name: Name identifying this training run.
        max_episodes: Maximum number of episodes for the run.
        experiment_name: Name of the experiment, recorded in the config.

    Returns:
        The environment config dict: command topics, the reset spec
        (zero the actuators, settle, then collect a torque reference),
        and run metadata (episode counts, step budget, names).
    """
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.PROP: Topics.PROP_CMD,
            Nodes.MOTOR: Topics.MOTOR_CMD,
            Nodes.VISION: Topics.VISION_CMD,
            Nodes.TORQUE: Topics.TORQUE_CMD,
            Nodes.FILTER: Topics.FILTER_CMD,
        },
        "reset_spec": [
            [
                (
                    Nodes.MOTOR,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": [0.0],
                            "wait": False,
                        },
                    ),
                ),
                (
                    Nodes.PROP,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "speed",
                            "values": [
                                PROP_BASELINE,
                                PROP_BASELINE,
                                PROP_BASELINE,
                            ],
                            "wait": False,
                        },
                    ),
                ),
                (
                    Nodes.MOTOR,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "position",
                            "values": [0.0],
                            "wait": True,
                        },
                    ),
                ),
            ],
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="sleep",
                        data={"duration": RESET_ENV_SLEEP_S},
                    ),
                ),
            ],
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="data_collection",
                        data={
                            "topic": Topics.TORQUE_FILTERED,
                            "fn": functools.partial(
                                collect_torque_reference,
                                torque_topic=Topics.TORQUE_FILTERED,
                                output_key=TORQUE_REFERENCE_KEY,
                                window_size=30,
                                stable_after=3.0,
                                stability_range=(0.0, 0.095),
                            ),
                        },
                    ),
                ),
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": MAX_STEPS_PER_EPISODE,
    }
