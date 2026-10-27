"""Process configs builder for foil_control (setup_v1).

The foil and the load cell use the shared device configs
(``shared/configs/kstx06plus.yaml`` and ``load_cell.yaml``): the foil's
joints, signs and limits, and the load cell's node and noise, are the
devices', with optional run-specific overrides. The propellers run on the shared
MyActuator config (``myactuator.yaml``) with the run's IDs and full-scale
speeds. The agent runs on the config built for it (see
``configs/agents.py``), through its type's launcher.
"""

from __future__ import annotations

from typing import Any

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Nodes
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import MotorLayout

# The launcher of each agent type the experiment builds.
_AGENT_LAUNCHERS: dict[str, str] = {
    "ppo": "launch_ppo_agent",
    "dreamer": "launch_dreamer_agent",
    "beacon": "launch_beacon_agent",
    "oracle": "launch_pose_oracle",
}


def _propellers_config(propellers: MotorLayout) -> dict[str, Any]:
    """The shared MyActuator config, with the propellers' IDs and speeds.

    Args:
        propellers: The propellers that drive the flow.

    Returns:
        ``myactuator.yaml`` with ``motor_ids`` and ``max_actuation_speed``
        set, and its feedback logged but not published: no one observes
        the propellers' speeds.
    """
    config = load_shared_config("myactuator")
    config["motor_ids"] = list(propellers.motor_ids)
    config["max_actuation_speed"] = list(propellers.max_actuation_speed)
    config["publish_feedback"] = False
    return config


def build_process_configs(
    *,
    agent_type: str,
    agent_config: dict[str, Any],
    propellers: MotorLayout,
    foil_config: dict[str, Any] | None = None,
    load_cell_config: dict[str, Any] | None = None,
    on_overcurrent: str,
    max_overcurrent_trips: int,
    joint_range_deg: float,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs for a foil_control run.

    Args:
        agent_type: The agent's type, such as ``"ppo"``.
        agent_config: The agent's process config.
        propellers: The propellers that drive the flow, as drag_control's
            ``build_motor_layout`` lays them out with no cylinders.
        foil_config: Resolved foil settings, or the shared config if omitted.
        load_cell_config: Resolved load-cell settings, or the shared config.
        on_overcurrent: What a joint's over-current trip does, ``"stop"``
            or ``"continue"``; the foil's config checks it.
        max_overcurrent_trips: Carrying on, the trips each joint may have.
        joint_range_deg: How far each joint may turn either way, deg: the
            foil's ``max_angle_deg``, which its config caps at the joints'
            ceiling.

    Returns:
        Mapping from process name to its process config: the foil, the
        load cell, the propellers and the agent.

    Raises:
        ValueError: On an agent type the experiment does not build.
    """
    try:
        agent_launcher = _AGENT_LAUNCHERS[agent_type]
    except KeyError as error:
        raise ValueError(
            f"Unknown agent_type {agent_type!r}; foil_control builds "
            f"{sorted(_AGENT_LAUNCHERS)}."
        ) from error
    return {
        Nodes.FOIL: {
            "type": "foil",
            "launch_fn_name": "launch_actuator",
            "config": {
                **(
                load_shared_config("kstx06plus")
                if foil_config is None
                else foil_config
                ),
                "on_overcurrent": on_overcurrent,
                "max_overcurrent_trips": max_overcurrent_trips,
                "max_angle_deg": joint_range_deg,
            },
        },
        Nodes.LOADCELL: {
            "type": "loadcell",
            "launch_fn_name": "launch_load_cell",
            "config": (
                load_shared_config("load_cell")
                if load_cell_config is None
                else load_cell_config
            ),
        },
        Nodes.PROPELLERS: {
            "type": "propellers",
            "launch_fn_name": "launch_actuator",
            "config": _propellers_config(propellers),
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": agent_launcher,
            "config": agent_config,
        },
    }
