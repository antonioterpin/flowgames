"""Device, reset and viewer configuration for the flow-tracking task."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.flow_tracking.collect import rectified_shape
from experiments.flow_tracking.configs.network import Nodes, Topics
from experiments.flow_tracking.task import VIEWER_PANELS
from experiments.shared.agent_builders import build_dreamer_config
from experiments.shared.agents_config import Agents
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import MotorLayout
from experiments.shared.node_configs import (
    load_filter_bank_config,
    load_vision_config,
)
from experiments.shared.run_storage import storage_vision_overrides
from experiments.shared.viewer import motor_layout_panels, select_viewer_views
from flowgames.environment.types import FlowGamesCmd


def build_process_configs(
    config: Mapping[str, Any],
    layout: MotorLayout,
    *,
    output_dir: str,
    observations: Sequence[str],
    previous_action: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build the camera, motors, Dreamer and optional previous-action relay.

    Args:
        config: Resolved experiment settings.
        layout: Cylinder and propeller motor order and speed limits.
        output_dir: Run directory for model and learning logs.
        observations: Selected observation topics.
        previous_action: Include the relay for previous-action observations.

    Returns:
        Process settings for flow tracking.

    Raises:
        ValueError: If evaluation is requested without a trained checkpoint.
    """
    vision = load_vision_config(
        estimator=str(config["flow_estimator"]),
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
        overrides={
            **config["vision"],
            "flow_filter_configs": (
                [{"type": "AverageFilter", "parameters": {"window_size": 3}}]
                if config["flow_tracking"].get("include_flow_averaging", False)
                else []
            ),
            **storage_vision_overrides(dict(config["storage"])),
        },
    )
    vision["flow_input_height"], vision["flow_input_width"] = rectified_shape(
        vision["camera_config"]
    )
    motors = load_shared_config("myactuator")
    motors.update(
        motor_ids=list(layout.motor_ids),
        feedback_motor_ids=list(layout.motor_ids[: layout.n_cylinders]),
        max_actuation_speed=list(layout.max_actuation_speed),
    )
    agent = config["agent"]
    checkpoint = agent.get("load_model")
    overrides = dict(agent.get("dreamer_overrides") or {})
    if agent.get("eval", False):
        if not checkpoint:
            raise ValueError("Dreamer evaluation needs agent.load_model.")
        overrides["script"] = "eval_only"
    dreamer = build_dreamer_config(
        topics=Topics,
        nodes=Nodes,
        agents=Agents,
        action_dim=layout.n_cylinders,
        motor_speed_dim=layout.n_cylinders,
        observations=observations,
        flow_shape=(int(vision["flow_height"]), int(vision["flow_width"]), 2),
        max_episodes=int(agent["max_episodes"]),
        max_steps_per_episode=int(config["max_steps_per_episode"]),
        logdir=str(Path(output_dir) / "logs"),
        model_load_path=None if checkpoint is None else str(checkpoint),
        dreamer_configs=list(agent["dreamer_configs"]),
        dreamer_overrides=overrides,
    )
    if agent.get("eval", False):
        # Count reset observations too; the environment owns episode limits.
        dreamer["steps"] += int(agent["max_episodes"]) + 1
    return {
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": motors,
        },
        Nodes.VISION: {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": vision,
        },
        **(
            {
                Nodes.FILTER: {
                    "type": "filter_bank",
                    "launch_fn_name": "launch_filter_bank",
                    "config": load_filter_bank_config(
                        previous_action_dim=layout.n_cylinders
                    ),
                },
            }
            if previous_action
            else {}
        ),
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": "launch_dreamer_agent",
            "config": dreamer,
        },
    }


def build_env_config(
    config: Mapping[str, Any],
    layout: MotorLayout,
    *,
    training_run_name: str,
    previous_action: bool = False,
) -> dict[str, Any]:
    """Reset the motors to the baseline and wait for the flow to settle.

    Args:
        config: Resolved experiment settings and episode limits.
        layout: Motor order and normalized propeller baseline.
        training_run_name: Run identity used by logging.
        previous_action: Include lifecycle commands for the action relay.

    Returns:
        Environment settings with lifecycle commands for enabled processes.
    """
    motor_stages = [
        [
            (
                Nodes.MOTORS,
                FlowGamesCmd(
                    command="set_actuators",
                    data={
                        "actuation_mode": "speed",
                        "values": values,
                        "wait": False,
                    },
                ),
            )
        ]
        for values in ([0.0] * layout.n_total, list(layout.reset_baseline))
    ]
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.MOTORS: Topics.MOTORS_CMD,
            Nodes.VISION: Topics.VISION_CMD,
            **({Nodes.FILTER: Topics.FILTER_CMD} if previous_action else {}),
        },
        "reset_spec": [
            *motor_stages,
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="sleep",
                        data={"duration": float(config["reset_settle_s"])},
                    ),
                )
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": "flow_tracking",
        "training_run_name": training_run_name,
        "max_episodes": int(config["agent"]["max_episodes"]),
        "max_steps_per_episode": int(config["max_steps_per_episode"]),
    }


def build_viewer_config(
    layout: MotorLayout, views: Sequence[str]
) -> dict[str, Any]:
    """Select flow, tracking curves and motor panels for this experiment."""
    path = Path(__file__).parent / "configs" / "viewer.yaml"
    config = dict(gg.load_configuration(str(path)))
    config["views"]["tracking"] = {"panels": VIEWER_PANELS}
    config["views"]["motors"] = {
        "panels": motor_layout_panels(
            layout,
            action_topic=Topics.MOTOR_ACTION,
            speed_topic=Topics.MOTOR_SPEED,
            env_node=Nodes.ENV,
            motors_node=Nodes.MOTORS,
        )[: layout.n_cylinders]
    }
    return select_viewer_views(config, views)
