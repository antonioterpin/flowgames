"""Process configs builder for multielementwing_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from experiments.multielementwing_control.setup_v1.build_config import (
    PropellerLayout,
)
from experiments.multielementwing_control.setup_v1.configs.agents import (
    Agents,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.shared.composition import deep_merge, load_shared_config
from flowgames.actuation.factory import get_actuator_config_from_dict


def _multielementwing_config(
    values: Mapping[str, Any], control_hz: float
) -> dict[str, Any]:
    """Load the shared multielementwing config with the experiment's values.

    Args:
        values: The experiment's ``multielementwing`` section (home pose,
            bands, tare).
        control_hz: Rate the feedback is published at.

    Returns:
        The node config dict.
    """
    cfg = deep_merge(load_shared_config("multielementwing"), dict(values))
    cfg["sampling_hz"] = control_hz
    get_actuator_config_from_dict(cfg)
    return cfg


def _motors_config(
    layout: PropellerLayout, control_hz: float
) -> dict[str, Any]:
    """Load the MyActuator config with the propellers of the preset.

    Args:
        layout: The propeller layout.
        control_hz: Rate the speeds are published at.

    Returns:
        The node config dict.
    """
    cfg = load_shared_config("myactuator")
    cfg["motor_ids"] = list(layout.motor_ids)
    cfg["max_actuation_speed"] = list(layout.max_actuation_speed)
    cfg["sampling_hz"] = control_hz
    get_actuator_config_from_dict(cfg)
    return cfg


def build_process_configs(
    *,
    active_elements: int,
    layout: PropellerLayout,
    control_hz: float,
    multielementwing: Mapping[str, Any],
    agent_process: dict[str, Any],
    vision_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs of a multielementwing_control run.

    Args:
        active_elements: Number of active elements the agent commands and
            observes.
        layout: The propeller layout.
        control_hz: Rate of the observation and of both actuator nodes'
            feedback.
        multielementwing: The experiment's ``multielementwing`` section.
        agent_process: Validated agent process and its launcher.
        vision_config: Camera settings when live flow is observed.

    Returns:
        Mapping from node name to its process config (multielementwing,
        propellers, filter bank and the selected agent).
    """
    configs = {
        Nodes.MULTIELEMENTWING: {
            "type": "multielementwing",
            "launch_fn_name": "launch_actuator",
            "config": _multielementwing_config(multielementwing, control_hz),
        },
        Nodes.MOTORS: {
            "type": "motors",
            "launch_fn_name": "launch_actuator",
            "config": _motors_config(layout, control_hz),
        },
        Nodes.FILTER: {
            "type": "filter_bank",
            "launch_fn_name": "launch_filter_bank",
            "config": {
                "active_elements": active_elements,
                "output_topic": Topics.OBSERVATION,
                "sampling_hz": control_hz,
                "publish": True,
                "log": True,
            },
        },
        Agents.AGENT_0: agent_process,
    }
    if vision_config is not None:
        configs[Nodes.VISION] = {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": vision_config,
        }
    return configs
