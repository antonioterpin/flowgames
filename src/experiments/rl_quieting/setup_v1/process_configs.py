"""Process configs builder for rl_quieting (setup_v1)."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from experiments.rl_quieting.setup_v1.build_config import MotorLayout
from experiments.rl_quieting.setup_v1.configs.agents import Agents
from experiments.rl_quieting.setup_v1.configs.dreamer_agent import (
    build_dreamer_agent_config,
)
from experiments.rl_quieting.setup_v1.configs.network import Nodes, Topics
from experiments.rl_quieting.setup_v1.configs.oracle_agent import (
    build_oracle_agent_config,
)
from experiments.shared.agent_spec import resolve_agent_launcher
from experiments.shared.composition import load_shared_config
from experiments.shared.node_configs import (
    load_filter_bank_config,
    load_vision_config,
    resolve_vision_config_demand,
)
from experiments.shared.sim_channel import torque_sensor_config
from experiments.shared.sine import SineSpec

# Agent types rl_quieting runs (``agent.type``): Dreamer learns; the oracle
# is the scripted-sine baseline (``agent=oracle`` / ``agent=static``).
SUPPORTED_AGENTS: tuple[str, ...] = ("dreamer", "oracle")


def _motors_config(layout: MotorLayout) -> dict[str, Any]:
    """Load the MyActuator config and inject the resolved motor layout.

    Args:
        layout: Resolved motor layout supplying the CAN ids and per-motor
            max actuation speeds.

    Returns:
        The MyActuator config dict.
    """
    cfg = load_shared_config("myactuator")
    cfg["motor_ids"] = list[int](layout.motor_ids)
    cfg["max_actuation_speed"] = list[float](layout.max_actuation_speed)
    return cfg


def build_vision_config(
    *,
    estimator: str,
    overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    """The vision node, whose flow feeds the observation and the reward.

    The flow always publishes, since the reward scores it even when the
    agent does not observe it.

    Args:
        estimator: The flow estimator's name.
        overrides: Edits applied to the composed vision config.

    Returns:
        The vision-node config dict.
    """
    config = load_vision_config(
        estimator=estimator,
        image_topic=Topics.VISION_IMAGES,
        flow_topic=Topics.VISION_FLOW,
        overrides=overrides,
    )
    config, _ = resolve_vision_config_demand(config, flow_required=True)
    return config


def build_process_configs(
    *,
    agent_type: str,
    layout: MotorLayout,
    observations: Collection[str],
    estimator: str,
    vision_overrides: dict[str, Any] | None,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    agent_load_model: str | None = None,
    dreamer_configs: Sequence[str] | None = None,
    dreamer_overrides: Mapping[str, Any] | None = None,
    sine: SineSpec | None = None,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs for an rl_quieting run.

    Args:
        agent_type: The agent; one of :data:`SUPPORTED_AGENTS`.
        layout: Resolved motor layout (the agent's action dim and the
            motor-speed observation width).
        observations: The agent's optional observation topics; the
            torque node only runs when the torque is one of them.
        estimator: The observation flow's estimator name.
        vision_overrides: Edits applied to the composed vision config.
        max_episodes: Episodes per run.
        max_steps_per_episode: Steps per episode.
        model_save_path: Path to persist the trained model.
        logdir: Agent log directory.
        agent_load_model: Optional checkpoint to resume from.
        dreamer_configs: Dreamer config blocks merged in order.
        dreamer_overrides: Dotted Dreamer config keys applied last.
        sine: The oracle's sine; required exactly for the oracle.

    Returns:
        Mapping from node name to its process config.

    Raises:
        ValueError: If ``agent_type`` is not supported, or the oracle has
            no sine.
    """
    if agent_type not in SUPPORTED_AGENTS:
        raise ValueError(
            f"rl_quieting runs {list(SUPPORTED_AGENTS)}, not "
            f"{agent_type!r}."
        )
    vision_config = build_vision_config(
        estimator=estimator,
        overrides=vision_overrides,
    )
    flow_shape = (
        int(vision_config["flow_height"]),
        int(vision_config["flow_width"]),
        2,
    )
    if agent_type == "oracle":
        if sine is None:
            raise ValueError("The oracle agent needs its agent.sine section.")
        agent_cfg = build_oracle_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            observations=observations,
            flow_shape=flow_shape,
            sine=sine,
        )
    else:
        agent_cfg = build_dreamer_agent_config(
            action_dim=layout.n_cylinders,
            motor_speed_dim=layout.n_total,
            observations=observations,
            flow_shape=flow_shape,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=model_save_path,
            logdir=logdir,
            model_load_path=agent_load_model,
            dreamer_configs=dreamer_configs,
            dreamer_overrides=dreamer_overrides,
        )

    configs: dict[str, dict[str, Any]] = {
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": _motors_config(layout),
        },
        Nodes.VISION: {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": vision_config,
        },
        Nodes.FILTER: {
            "type": "filter_bank",
            "launch_fn_name": "launch_filter_bank",
            "config": load_filter_bank_config(
                previous_action_dim=layout.n_cylinders
            ),
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": resolve_agent_launcher(agent_type),
            "config": agent_cfg,
        },
    }
    if Topics.TORQUE_FILTERED in observations:
        configs[Nodes.TORQUE] = {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": torque_sensor_config(""),
        }
    return configs
