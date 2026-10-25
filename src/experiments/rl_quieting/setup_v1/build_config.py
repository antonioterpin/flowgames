"""Environment configuration for rl_quieting (setup_v1).

The motor layout is the shared setup-v1 one: cylinders first (the only
motors the agent commands), propellers after them, held at their reset
baseline. What changes from drag_control is the reward: it scores the
observation flow field instead of the torque, so the reset collects a
flow baseline instead of a torque reference.
"""

from __future__ import annotations

import functools
from collections.abc import Collection
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.rl_quieting.setup_v1.configs.network import Nodes, Topics
from experiments.rl_quieting.shared.flow_rewards import (
    FlowMetric,
    FlowRewardSpec,
    collect_flow_reference,
)
from experiments.shared.motor_layout import MotorLayout, build_motor_layout
from experiments.shared.viewer import motor_layout_panels
from flowgames.environment.types import FlowGamesCmd

__all__ = [
    "REWARD_FN_NAME",
    "REWARD_REFERENCE_KEY",
    "MotorLayout",
    "build_env_config",
    "build_motor_layout",
    "build_viewer_config",
]

# Name the agent's reward function is registered under.
REWARD_FN_NAME: str = "flow_reward"
# ``state.extra`` key of the reset-time reward baseline.
REWARD_REFERENCE_KEY: str = "flow_reward_reference"

_VIEWER_CFG: Path = Path(__file__).resolve().parent / "configs" / "viewer.yaml"

_COMMAND_TOPICS: dict[str, str] = {
    Nodes.MOTORS: Topics.MOTORS_CMD,
    Nodes.VISION: Topics.VISION_CMD,
    Nodes.TORQUE: Topics.TORQUE_CMD,
    Nodes.FILTER: Topics.FILTER_CMD,
}


def build_env_config(
    *,
    training_run_name: str,
    layout: MotorLayout,
    max_episodes: int,
    max_steps_per_episode: int,
    reset_settle_s: float,
    experiment_name: str,
    reward_spec: FlowRewardSpec,
    baseline_skip_samples: int,
    baseline_n_samples: int,
    running_nodes: Collection[str],
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for rl_quieting.

    The reset zeroes every motor, brings the propellers to their baseline,
    waits ``reset_settle_s``, and -- for a ``baseline``-referenced reward
    -- averages the reward metric over the flow (``vision.flow``) into
    ``state.extra[REWARD_REFERENCE_KEY]``.

    Args:
        training_run_name: Name identifying this training run.
        layout: Resolved motor layout (sets the reset action dim).
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Seconds the reset waits for the flow to settle.
        experiment_name: Name of the experiment.
        reward_spec: What the reward scores; its metric is the baseline.
        baseline_skip_samples: Flow fields that prime the baseline metric
            without being averaged.
        baseline_n_samples: Flow fields averaged into the baseline.
        running_nodes: The nodes the run launches; each takes lifecycle
            commands on its command topic.

    Returns:
        The env config dict for :class:`FlowGamesEnvironment`.
    """
    reset_zeros: list[float] = [0.0] * layout.n_total
    reset_baseline: list[float] = list[float](layout.reset_baseline)
    reset_spec: list[list[tuple[str, FlowGamesCmd]]] = [
        [
            (
                Nodes.MOTORS,
                FlowGamesCmd(
                    command="set_actuators",
                    data={
                        "actuation_mode": "speed",
                        "values": reset_zeros,
                        "wait": False,
                    },
                ),
            ),
        ],
        [
            (
                Nodes.MOTORS,
                FlowGamesCmd(
                    command="set_actuators",
                    data={
                        "actuation_mode": "speed",
                        "values": reset_baseline,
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
    ]
    if reward_spec.reference == "baseline":
        reset_spec.append(
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="data_collection",
                        data={
                            "topic": Topics.VISION_FLOW,
                            "fn": functools.partial(
                                collect_flow_reference,
                                # Its own metric: collection must not move
                                # the reward's running mean.
                                metric=FlowMetric(reward_spec),
                                output_key=REWARD_REFERENCE_KEY,
                                n_samples=baseline_n_samples,
                                skip_samples=baseline_skip_samples,
                            ),
                        },
                    ),
                ),
            ]
        )
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            node: topic
            for node, topic in _COMMAND_TOPICS.items()
            if node in running_nodes
        },
        "reset_spec": reset_spec,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }


def build_viewer_config(
    layout: MotorLayout, *, observations: Collection[str]
) -> dict[str, Any]:
    """Viewer config: the camera pair, the flow, and one panel per motor.

    The static parts (ports, rates, the image and flow streams) come from
    ``configs/viewer.yaml``; the motor panels follow the resolved layout
    (see :func:`motor_layout_panels`), and the filtered torque gets a
    panel when the agent observes it -- otherwise its node does not run.

    Args:
        layout: Resolved motor layout whose motors each get a panel.
        observations: The agent's optional observation topics.

    Returns:
        The viewer config dict, ready to serve.
    """
    config = dict(gg.load_configuration(str(_VIEWER_CFG)))
    panels: list[dict[str, Any]] = list(config.get("panels") or [])
    if Topics.TORQUE_FILTERED in observations:
        panels.append(
            {
                "name": "Torque",
                "unit": "N·m",
                "series": [
                    {
                        "label": "filtered",
                        "topic": Topics.TORQUE_FILTERED,
                        "kind": "scalar",
                        "node": Nodes.TORQUE,
                    }
                ],
            }
        )
    panels += motor_layout_panels(
        layout,
        action_topic=Topics.MOTOR_ACTION,
        speed_topic=Topics.MOTOR_SPEED,
        env_node=Nodes.ENV,
        motors_node=Nodes.MOTORS,
    )
    config["panels"] = panels
    return config
