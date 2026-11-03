"""Build the foil experiment's reset stages and episode configuration."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.motor_layout import MotorLayout
from flowgames.actuation.hw.kstx06plus.config import FOIL_JOINT_NODES
from flowgames.environment.types import FlowGamesCmd


def build_env_config(
    *,
    training_run_name: str,
    max_episodes: int,
    max_steps_per_episode: int,
    reset_settle_s: float,
    experiment_name: str,
    propellers: MotorLayout,
    reset_foil_targets: Sequence[float] | None = None,
    reset_neutral_s: float = 0.0,
    reset_agent: str | None = None,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for foil_control.

    Args:
        training_run_name: Name identifying this training run.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Wait after reaching the reset pose and setting
            propeller speeds.
        experiment_name: Name of the experiment.
        propellers: Propeller layout and reset speeds.
        reset_foil_targets: Normalized pose to reach before the episode.
        reset_neutral_s: Rest at neutral before moving to the selected pose.
        reset_agent: Agent supplying the candidate pose at each reset.

    Returns:
        The env config dict with ``reset_spec``, command topics, and run
        metadata for :class:`FlowGamesEnvironment`.
    """
    for name, value in (
        ("reset_settle_s", reset_settle_s),
        ("reset_neutral_s", reset_neutral_s),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    pose_stages = []
    if reset_foil_targets is not None:
        targets = list(reset_foil_targets)
        if len(targets) != len(FOIL_JOINT_NODES) or any(
            not np.isfinite(value) or abs(value) > 1 for value in targets
        ):
            raise ValueError("reset_foil_targets needs one action per joint")
        if reset_neutral_s:
            pose_stages.append(
                [
                    (
                        Nodes.ENV,
                        FlowGamesCmd(
                            command="sleep", data={"duration": reset_neutral_s}
                        ),
                    )
                ]
            )
        pose_stages.append(
            [
                (
                    Nodes.FOIL,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "position",
                            "values": targets,
                            "wait": True,
                        },
                    ),
                )
            ]
        )
    if reset_agent is not None:
        if reset_foil_targets is not None:
            raise ValueError(
                "Choose a fixed reset pose or an agent-supplied pose"
            )
        pose_stages.append(
            [
                (
                    Nodes.FOIL,
                    FlowGamesCmd(
                        command="set_actuators",
                        data={
                            "actuation_mode": "position",
                            "wait": True,
                            "values": {
                                "from_agent": reset_agent,
                                "key": "pose",
                            },
                        },
                    ),
                )
            ]
        )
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
                            "values": list(propellers.reset_baseline),
                            "wait": False,
                        },
                    ),
                ),
            ],
            *pose_stages,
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
