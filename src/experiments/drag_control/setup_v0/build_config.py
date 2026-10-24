"""Environment configuration factory for drag_control (setup_v0).

Setup v0 has a fixed hardware layout (3 Apisqueen propellers on one node
plus a single Maxon EPOS2 cylinder motor on another), so there is no
dynamic ``MotorLayout`` to resolve--just a single
:func:`build_env_config` used by both PPO and Dreamer runs.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.drag_control.setup_v0.configs.network import Nodes, Topics
from experiments.shared.composition import load_shared_config
from experiments.shared.data_collection import collect_torque_reference
from flowgames.actuation.units import overlay_scales
from flowgames.environment.types import FlowGamesCmd

TORQUE_REFERENCE_KEY: str = "torque_reference"

_VIEWER_CFG: Path = Path(__file__).resolve().parent / "configs" / "viewer.yaml"


def build_env_config(
    *,
    training_run_name: str,
    max_episodes: int,
    max_steps_per_episode: int,
    prop_baseline: float,
    reset_settle_s: float,
    experiment_name: str,
    reset_sim: bool,
    vision_required: bool = True,
) -> dict[str, Any]:
    """Build the env config (reset_spec + metadata) for drag_control.

    Args:
        training_run_name: Name identifying this training run.
        max_episodes: Maximum number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        prop_baseline: Normalized propeller speed applied at reset and
            held for the whole episode.
        reset_settle_s: Seconds the reset waits for the flow to settle
            before the torque reference is collected.
        experiment_name: Name of the experiment, recorded in the config.
        reset_sim: Whether a simulated water channel is live for the
            run; adds the reset stage that clears its state between
            episodes.
        vision_required: Whether vision participates in lifecycle commands.

    Returns:
        The environment config dict: command topics, the reset spec
        (zero the actuators, settle, then collect a torque reference),
        and run metadata (episode counts, step budget, names).
    """
    # Unlike the open-loop sweeps, the torque reference is collected on
    # both backends: the reward is reference-relative, so a sim run
    # without the reference would raise on its first reward.
    reset_spec: list[list[tuple[str, FlowGamesCmd]]] = []
    if reset_sim:
        reset_spec.append(
            [
                (
                    Nodes.TORQUE,
                    FlowGamesCmd(command="reset_simulation", data={}),
                ),
            ]
        )
    return {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.PROP: Topics.PROP_CMD,
            Nodes.MOTOR: Topics.MOTOR_CMD,
            **({Nodes.VISION: Topics.VISION_CMD} if vision_required else {}),
            Nodes.TORQUE: Topics.TORQUE_CMD,
            Nodes.FILTER: Topics.FILTER_CMD,
        },
        "reset_spec": [
            *reset_spec,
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
                                prop_baseline,
                                prop_baseline,
                                prop_baseline,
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
                        data={"duration": reset_settle_s},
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
        "max_steps_per_episode": max_steps_per_episode,
    }


def build_viewer_config(*, flow_field: bool = False) -> dict[str, Any]:
    """Viewer config for a v0 run: torque plus the cylinder overlay.

    The static parts (ports, rates, the torque panel) come from
    ``configs/viewer.yaml``; the cylinder panel is generated here so its
    command/feedback overlay follows ``max_actuation_speed`` (RPM) from
    the shared Maxon config (see :func:`overlay_scales`). The propellers
    get no panel: the agent never commands them (the reset holds them at
    the baseline through the command topic, so no action topic carries a
    value) and the Apisqueen node publishes no feedback.

    Returns:
        The viewer config dict, ready to serve.
    """
    config = dict(gg.load_configuration(str(_VIEWER_CFG)))
    if flow_field:
        config["streams"] = [
            {
                "name": "Flow",
                "topic": Topics.VISION_FLOW,
                "kind": "flow",
                "node": Nodes.VISION,
                "transform": "flow_viz",
            }
        ]
    panels: list[dict[str, Any]] = list(config.get("panels", []))
    max_rpm = float(load_shared_config("maxon")["max_actuation_speed"])
    cmd_scale, fb_scale = overlay_scales(max_rpm)
    panels.append(
        {
            "name": "Cylinder",
            "unit": "rpm",
            "series": [
                {
                    "label": "commanded",
                    "topic": Topics.MOTOR_ACTION,
                    "kind": "feedback",
                    "index": 0,
                    "scale": cmd_scale,
                    "node": Nodes.ENV,
                },
                {
                    "label": "measured",
                    "topic": Topics.MOTOR_SPEED,
                    "kind": "feedback",
                    "index": 0,
                    "scale": fb_scale,
                    "node": Nodes.MOTOR,
                },
            ],
        }
    )
    config["panels"] = panels
    return config
