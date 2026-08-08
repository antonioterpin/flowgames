"""Base configuration factory for vision scaling setup-v0.

This setup runs fixed motor and propeller sine teams alongside a configurable
vision component.
"""

from __future__ import annotations

import functools
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import goggles as gg

from experiments.shared.agents import launch_sine_agent
from experiments.shared.data_collection import collect_torque_reference
from experiments.shared.sim_channel import torque_sensor_config
from experiments.shared.sine import (
    SineSpec,
    parse_sine,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.agents import (
    team_agent_id,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.network import (
    Nodes,
    Topics,
)
from flowgames.actuation import launch_actuator
from flowgames.actuation.units import overlay_scales
from flowgames.environment.types import FlowGamesCmd
from flowgames.rates import pull_hz_for
from flowgames.settings import RUN_ON_HARDWARE
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor
from flowgames.vision.camera_launcher import launch_camera

VisionMode = Literal["images", "flow", "images_flow"]

PROP_BASELINE = 0.23
RESET_ENV_SLEEP_S = 60.0 if RUN_ON_HARDWARE else 0.0
TORQUE_REFERENCE_KEY = "torque_reference"
_SHARED_CFG_DIR = "src/experiments/shared/configs"
_VIEWER_CFG = Path(__file__).resolve().parent / "configs" / "viewer.yaml"
_ALLOWED_TEAM_NAMES = frozenset({"motor", "prop"})
_VALID_MODES = frozenset({"images", "flow", "images_flow"})
_N_PROPS = 3
_DC_WINDOW_SIZE = 30
_DC_STABLE_AFTER_S = 3.0 if RUN_ON_HARDWARE else 1.0
_DC_STABILITY_RANGE = (0.0, 0.095) if RUN_ON_HARDWARE else (-0.05, 0.05)

_FF_ESTIMATOR: dict[str, Any] = {
    "estimator": "dis_jax",
    "estimate_type": "flow",
    "config": {
        "jit": True,
        "preset": 1,
        "patch_size": 19,
        "patch_stride": 3,
        "grad_desc_iters": 16,
        "var_refine_iters": 0,
        "use_mean_normalization": False,
        "use_spatial_propagation": False,
        "use_temporal_propagation": False,
        "start_level": 1,
        "levels": 3,
        "level_steps": 1,
        "output_full_res": True,
        "preprocess": [
            {"name": "resize_image", "target_height": 256, "target_width": 256},
            {"name": "intensity_capping", "n": 1.1},
        ],
        "postprocess": [
            {"name": "resize_flow", "target_height": 256, "target_width": 256},
            {"name": "temporal_smoothing_ema", "alpha": 0.5},
        ],
    },
}


@dataclass(frozen=True)
class TeamSpec:
    """Resolved fixed-policy sine team."""

    name: str
    sine: SineSpec
    max_actuation_speed: float | None = None


def teams_from_config(
    teams_config: dict[str, dict[str, Any]],
) -> list[TeamSpec]:
    """Resolve the motor and propeller team mapping.

    Args:
        teams_config: Team-name mapping containing a ``sine`` mapping and
            optional ``max_actuation_speed`` value for each team.

    Returns:
        List of resolved TeamSpec objects for the motor and propeller teams.
    """
    if not teams_config:
        raise ValueError("teams config is empty")
    teams: list[TeamSpec] = []
    for name, team_config in teams_config.items():
        if name not in _ALLOWED_TEAM_NAMES:
            raise ValueError(
                f"team '{name}': must be one of "
                f"{sorted(_ALLOWED_TEAM_NAMES)}"
            )
        sine = parse_sine(
            team_config.get("sine") or {}, context=f"team '{name}'"
        )
        max_speed = team_config.get("max_actuation_speed")
        teams.append(
            TeamSpec(
                name=name,
                sine=sine,
                max_actuation_speed=(
                    float(max_speed) if max_speed is not None else None
                ),
            )
        )
    return teams


def _scaling_axes(
    config: dict[str, Any],
) -> tuple[int, float, VisionMode]:
    """Extract and validate the experiment scaling axes.

    Args:
        config: Resolved Hydra configuration.

    Returns:
        A tuple of ``(image_shape, topic_hz, vision_mode)``, where
        ``image_shape`` controls the published vision payload size,
        ``topic_hz`` is the common experiment publication/control rate,
        and ``vision_mode`` selects the published vision topics.

    Raises:
        ValueError: If a scaling axis is invalid.
    """
    image_shape = int(config["image_shape"])
    topic_hz = float(config["topic_hz"])
    mode_value = str(config["vision_mode"])
    if image_shape <= 0:
        raise ValueError("image_shape must be positive.")
    if topic_hz <= 0.0:
        raise ValueError("topic_hz must be positive.")
    if mode_value not in _VALID_MODES:
        raise ValueError(
            f"vision_mode must be one of {sorted(_VALID_MODES)}, "
            f"got {mode_value!r}."
        )
    return image_shape, topic_hz, cast(VisionMode, mode_value)


def _selected_vision_topics(mode: VisionMode) -> list[str]:
    """Return the vision topics selected by the experiment mode."""
    if mode == "images":
        return [Topics.IMAGES]
    if mode == "flow":
        return [Topics.FLOW]
    return [Topics.IMAGES, Topics.FLOW]


def build_vision_config(config: dict[str, Any]) -> dict[str, Any]:
    """Build the vision component configuration.

    Args:
        config: Resolved Hydra configuration.

    Returns:
        Vision component configuration for camera acquisition, image and
        flow publication, flow estimation, and logging.
    """
    image_shape, topic_hz, mode = _scaling_axes(config)
    publish_image = mode in ("images", "images_flow")
    publish_flow = mode in ("flow", "images_flow")
    estimator = deepcopy(_FF_ESTIMATOR)
    estimator_config = estimator["config"]
    estimator_config["postprocess"][0].update(
        target_height=image_shape, target_width=image_shape
    )
    log_period = config.get("log_full_s")
    vision: dict[str, Any] = {
        "sampling_hz": {"image": topic_hz, "flow": topic_hz},
        "image_display_shape": None,
        "publish": {
            "image": publish_image,
            "flow": publish_flow,
            "seeding_density": False,
        },
        "log": {
            "image": False,
            "flow": False,
            "seeding_density": False,
        },
        "log_full_s": {
            "image": (
                float(log_period) if publish_image and log_period else None
            ),
            "flow": (
                float(log_period) if publish_flow and log_period else None
            ),
        },
        "image_topic": Topics.IMAGES,
        "flow_topic": Topics.FLOW,
        "image_width": image_shape,
        "image_height": image_shape,
        "flow_width": image_shape,
        "flow_height": image_shape,
        "ff_estimator_config": estimator,
        "gpu": config["vision_gpu"],
        "preallocate": True,
        "preallocate_fraction": 0.75,
    }
    if RUN_ON_HARDWARE:
        vision["camera_config"] = {
            "camera_model": "optolution",
            "buffer_size": 100,
            "frame_rate": topic_hz,
            "image_height": 904,
            "image_width": 1156,
            "offset_x": 172,
            "offset_y": 168,
            "pixel_format": "Mono8",
            "triggered_mode": True,
            "detect_laser_port": True,
            "laser_port": "/dev/ttyUSB2",
            "laser_name": "LDPS_ETH1",
            "laser_baud_rate": 9600,
            "laser_freq": 60,
            "laser_ener_percent": 100,
            "laser_interf": 2500,
        }
    else:
        vision["camera_config"] = {
            "camera_model": "optolution",
            "image_width": 1024,
            "image_height": 1024,
            "triggered_mode": False,
            "sim_config": {
                "image_shape": [1024, 1024],
                "seeding_density_range": [0.005, 0.005],
                "diameter_ranges": [[2, 4]],
                "intensity_ranges": [[120, 255]],
                "initial_flow": {"kind": "vortex", "shift": 4.0},
                "pregenerate_pairs": 64,
                "frame_rate": topic_hz,
                "frame_jitter_s": 0.0,
            },
        }
    return vision


def _motor_config(motor_team: TeamSpec | None) -> dict[str, Any]:
    config = dict(gg.load_configuration(f"{_SHARED_CFG_DIR}/maxon.yaml"))
    if motor_team is not None and motor_team.max_actuation_speed is not None:
        config["max_actuation_speed"] = motor_team.max_actuation_speed
    return config


def build_viewer_config(
    config: dict[str, Any], teams: list[TeamSpec]
) -> dict[str, Any]:
    """Build team panels and the selected vision streams."""
    image_shape, topic_hz, mode = _scaling_axes(config)
    viewer = deepcopy(gg.load_configuration(str(_VIEWER_CFG)))
    selected_topics = set(_selected_vision_topics(mode))
    viewer["streams"] = [
        stream
        for stream in viewer["streams"]
        if stream["topic"] in selected_topics
    ]
    panels = list(viewer.get("panels", []))
    motor_team = next((team for team in teams if team.name == "motor"), None)
    if motor_team is not None:
        max_rpm = float(_motor_config(motor_team)["max_actuation_speed"])
        command_scale, feedback_scale = overlay_scales(max_rpm)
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
                        "scale": command_scale,
                        "node": Nodes.ENV,
                    },
                    {
                        "label": "measured",
                        "topic": Topics.MOTOR_SPEED,
                        "kind": "feedback",
                        "index": 0,
                        "scale": feedback_scale,
                        "node": Nodes.MOTOR,
                    },
                ],
            }
        )
    if any(team.name == "prop" for team in teams):
        panels.append(
            {
                "name": "Propellers",
                "unit": "throttle",
                "series": [
                    {
                        "label": f"prop {index}",
                        "topic": Topics.PROP_ACTION,
                        "kind": "feedback",
                        "index": index,
                        "node": Nodes.ENV,
                    }
                    for index in range(_N_PROPS)
                ],
            }
        )
    viewer["panels"] = panels
    viewer["image_obs_shape"] = [image_shape, image_shape]
    viewer["port"] = int(config["viewer_port"])
    viewer["pull_hz"] = pull_hz_for(topic_hz)
    return viewer


def build_base_configs(config: dict[str, Any], teams: list[TeamSpec]) -> tuple[
    dict[str, dict[str, Any]],
    dict[str, Any],
    dict[str, Any],
    dict[str, list[str]],
]:
    """Build the fixed-policy component stack and vision process."""
    _, topic_hz, mode = _scaling_axes(config)
    motor_team = next((team for team in teams if team.name == "motor"), None)
    prop_team = next((team for team in teams if team.name == "prop"), None)

    motor_config = _motor_config(motor_team)
    motor_config["sampling_hz"] = topic_hz
    prop_config = dict(
        gg.load_configuration(f"{_SHARED_CFG_DIR}/apisqueen.yaml")
    )
    prop_config["sampling_hz"] = topic_hz
    torque_config = torque_sensor_config(_SHARED_CFG_DIR)
    if isinstance(torque_config, str):
        torque_config = dict(gg.load_configuration(torque_config))
    torque_config["sampling_hz"] = topic_hz
    process_configs: dict[str, dict[str, Any]] = {
        Nodes.PROP: {
            "type": "propellers",
            "launch_fn_name": "launch_actuator",
            "config": prop_config,
        },
        Nodes.MOTOR: {
            "type": "cylinder_motor",
            "launch_fn_name": "launch_actuator",
            "config": motor_config,
        },
        Nodes.TORQUE: {
            "type": "torque",
            "launch_fn_name": "launch_torque_sensor",
            "config": torque_config,
        },
        Nodes.VISION: {
            "type": "vision",
            "launch_fn_name": "launch_camera",
            "config": build_vision_config(config),
        },
    }
    for team in teams:
        agent_id = team_agent_id(team.name)
        is_motor = team.name == "motor"
        process_configs[agent_id] = {
            "type": "agent",
            "launch_fn_name": "launch_sine_agent",
            "config": {
                "agent_id": agent_id,
                "action_topic": (
                    Topics.MOTOR_ACTION if is_motor else Topics.PROP_ACTION
                ),
                "n_actuators": 1 if is_motor else _N_PROPS,
                "amp": team.sine.amp,
                "bias": team.sine.bias,
                "freq_hz": team.sine.freq_hz,
                "command_hz": topic_hz,
            },
        }
    launcher_fns = {
        "launch_actuator": launch_actuator,
        "launch_torque_sensor": launch_torque_sensor,
        "launch_camera": launch_camera,
        "launch_sine_agent": launch_sine_agent,
    }

    prop_reset_value = (
        prop_team.sine.bias if prop_team is not None else PROP_BASELINE
    )
    reset_spec: list[list[tuple[str, FlowGamesCmd]]] = [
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
                        "values": [prop_reset_value] * _N_PROPS,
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
                    command="sleep", data={"duration": RESET_ENV_SLEEP_S}
                ),
            )
        ],
    ]
    if not RUN_ON_HARDWARE:
        reset_spec.insert(
            0,
            [
                (
                    Nodes.TORQUE,
                    FlowGamesCmd(command="reset_simulation", data={}),
                )
            ],
        )
    if RUN_ON_HARDWARE:
        reset_spec.append(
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
                                window_size=_DC_WINDOW_SIZE,
                                stable_after=_DC_STABLE_AFTER_S,
                                stability_range=_DC_STABILITY_RANGE,
                            ),
                        },
                    ),
                )
            ]
        )
    env_config: dict[str, Any] = {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.PROP: Topics.PROP_CMD,
            Nodes.MOTOR: Topics.MOTOR_CMD,
            Nodes.TORQUE: Topics.TORQUE_CMD,
            Nodes.VISION: Topics.VISION_CMD,
        },
        "reset_spec": reset_spec,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
    }
    selected_topics = _selected_vision_topics(mode)
    agent_obs_specs = {
        team_agent_id(team.name): list(selected_topics) for team in teams
    }
    return process_configs, env_config, launcher_fns, agent_obs_specs
