"""Process configs builder for drag_control (setup_v0)."""

from __future__ import annotations

from typing import Any

from experiments.drag_control.common.agent_spec import (
    resolve_agent_launcher,
)
from experiments.drag_control.common.vision import load_vision_config
from experiments.drag_control.setup_v0.configs.agents import Agents
from experiments.drag_control.setup_v0.configs.dreamer_agent import (
    build_dreamer_agent_config,
)
from experiments.drag_control.setup_v0.configs.network import Nodes
from experiments.drag_control.setup_v0.configs.ppo_agent import (
    build_ppo_agent_config,
)

_CFG_DIR = "src/experiments/drag_control/setup_v0/configs"
_SHARED_CFG_DIR = "src/experiments/shared/configs"


def build_process_configs(
    *,
    agent_type: str,
    flow_field: bool,
    estimator: str,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs for a drag_control run.

    Args:
        agent_type: ``"ppo"`` or ``"dreamer"``.
        flow_field: Whether the agent observes the flow grid.
        estimator: Flow-field estimator name (matches a yaml in
            ``configs/flow_estimators/``).
        max_episodes: Episodes per run.
        max_steps_per_episode: Steps per episode.
        model_save_path: Path to persist the trained model.
        logdir: Dreamer log directory (unused for PPO).

    Returns:
        A mapping from node/agent name to its process config dict (type,
        launch function name, and config payload), ready to launch.
    """
    agent_launch = resolve_agent_launcher(agent_type)
    if agent_type == "ppo":
        agent_cfg: dict[str, Any] = build_ppo_agent_config(
            flow_field=flow_field,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=model_save_path,
        )
    else:
        agent_cfg = build_dreamer_agent_config(
            flow_field=flow_field,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=model_save_path,
            logdir=logdir,
        )

    return {
        Nodes.PROP: {
            "type": "propellers",
            "launch_fn_name": "launch_actuator",
            "config": f"{_SHARED_CFG_DIR}/apisqueen.yaml",
        },
        Nodes.MOTOR: {
            "type": "cylinder_motor",
            "launch_fn_name": "launch_actuator",
            "config": f"{_SHARED_CFG_DIR}/maxon.yaml",
        },
        Nodes.VISION: {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": load_vision_config(cfg_dir=_CFG_DIR, estimator=estimator),
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": f"{_SHARED_CFG_DIR}/torque_sensor.yaml",
        },
        Nodes.FILTER: {
            "type": "filter_bank",
            "launch_fn_name": "launch_filter_bank",
            "config": f"{_CFG_DIR}/filter_bank.yaml",
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": agent_launch,
            "config": agent_cfg,
        },
    }
