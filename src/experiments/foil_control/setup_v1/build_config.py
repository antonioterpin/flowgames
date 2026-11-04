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

from typing import Any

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
    reset_agent: str | None = None,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for foil_control.

    Args:
        training_run_name: Name identifying this training run.
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Seconds the reset waits, once every joint is home
            and the propellers have their speeds, for the flow and the
            forces to settle.
        reset_agent: Agent supplying a pose through reset options.
        experiment_name: Name of the experiment.
        propellers: The propellers that drive the flow, as drag_control's
            ``build_motor_layout`` lays them out with no cylinders.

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
                            "values": (
                                [0.0] * len(FOIL_JOINT_NODES)
                                if reset_agent is None
                                else {"from_agent": reset_agent, "key": "pose"}
                            ),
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
