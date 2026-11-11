"""Build foil-control processes from shared device and agent configs.

Resolved device settings include any machine-local and run-specific overrides.
"""

from __future__ import annotations

from typing import Any

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import MotorLayout

# The launcher of each agent type the experiment builds.
_AGENT_LAUNCHERS: dict[str, str] = {
    "ppo": "launch_ppo_agent",
    "dreamer": "launch_dreamer_agent",
    "beacon": "launch_beacon_agent",
    "replay": "launch_replay_agent",
    "ldmax_analysis": "launch_ldmax_analysis_agent",
    "static": "launch_oracle_agent",
}


def _propellers_config(
    propellers: MotorLayout, device_config: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The shared MyActuator config, with the propellers' IDs and speeds.

    Args:
        propellers: The propellers that drive the flow.
        device_config: Resolved actuator settings, or shared defaults.

    Returns:
        Device configuration with motor IDs, speed limits and feedback logging.
    """
    config = (
        load_shared_config("myactuator")
        if device_config is None
        else dict(device_config)
    )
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
    propeller_config: dict[str, Any] | None = None,
    vision_config: dict[str, Any] | None = None,
    network_camera: dict[str, Any] | None = None,
    force_mean: bool = False,
) -> dict[str, dict[str, Any]]:
    """Assemble the process configs for a foil_control run.

    Args:
        agent_type: The agent's type, such as ``"ppo"``.
        agent_config: The agent's process config.
        propellers: The propellers that drive the flow, as drag_control's
            ``build_motor_layout`` lays them out with no cylinders.
        network_camera: Optional network recording camera settings.
        foil_config: Resolved foil settings, or the shared config if omitted.
        load_cell_config: Resolved load-cell settings, or the shared config.
        propeller_config: Resolved actuator settings for the propellers,
            or the shared config if omitted.
        vision_config: Resolved camera/flow settings; omitted when not observed.
        force_mean: Publish cumulative episode force estimates.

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
    processes: dict[str, dict[str, Any]] = {
        Nodes.FOIL: {
            "type": "foil",
            "launch_fn_name": "launch_actuator",
            "config": (
                load_shared_config("kstx06plus")
                if foil_config is None
                else foil_config
            ),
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
            "config": _propellers_config(propellers, propeller_config),
        },
        Agents.AGENT_0: {
            "type": "agent",
            "launch_fn_name": agent_launcher,
            "config": agent_config,
        },
    }
    if vision_config is not None:
        processes[Nodes.VISION] = {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": vision_config,
        }
    if network_camera is not None:
        processes[Nodes.NETWORK_CAMERA] = {
            "type": "network_camera",
            "launch_fn_name": "launch_recording",
            "config": dict(network_camera),
        }
    if force_mean:
        processes[Nodes.FORCE_MEAN] = {
            "type": "filter_bank",
            "launch_fn_name": "launch_force_mean",
            "config": {
                "output_topic": Topics.FORCE_MEAN,
                "sampling_hz": 0,
                "publish": True,
                "log": True,
            },
        }
    return processes
