"""Setup-v0 component specs for the viewer demo (sim and hardware).

v0 = a single Maxon-driven cylinder, one torque sensor, and the PIV camera. The
configs branch on ``FLOWGAMES_SIM`` (via ``RUN_ON_HARDWARE``) only where sim and
hardware genuinely differ -- the camera backend and the laser. Everything else
(topics, rates, the agent) is shared, so v1 specializes by swapping this list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from experiments.common.viewer_demo import AgentSpec, ComponentSpec
from flowgames.settings import RUN_ON_HARDWARE

_CFG_DIR = Path(__file__).resolve().parent / "configs"

# --- Topics published on the bus (tapped by the viewer) ----------------------
IMAGES_TOPIC = "/vision/images"
FLOW_TOPIC = "/vision/flow"
TORQUE_TOPIC = "/torque/value"
MAXON_FEEDBACK_TOPIC = "/maxon/feedback"
MAXON_ACTION_TOPIC = "/maxon/action"
APISQUEEN_ACTION_TOPIC = "/apisqueen/action"

# --- Node names / ports ------------------------------------------------------
VISION = "vision"
TORQUE = "torque"
MAXON = "maxon"
APISQUEEN = "apisqueen"
AGENT_ID = "sine"
PROP_AGENT_ID = "props"

# Maxon cylinder: 150 RPM amplitude sinusoid at 1 Hz, normalized by its
# max_actuation_speed (500 RPM) -> 0.3.
_MAXON_MAX_RPM = 500.0
_MAXON_SINE_RPM = 150.0
# Apisqueen propellers: constant -0.25 (the agreed safety cap, |v| <= 0.25).
_PROP_THROTTLE = -0.25

# dis_jax optical-flow estimator (same in sim and hw); the image is resized to
# 256 then the flow to 64x64 (matching flow_width/flow_height below).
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
            {"name": "resize_flow", "target_height": 64, "target_width": 64},
            {"name": "temporal_smoothing_ema", "alpha": 0.5},
        ],
    },
}


def _vision_config() -> dict[str, Any]:
    """Camera + flow-estimator config; sim uses a self-contained static flow."""
    sim_image = 256
    config: dict[str, Any] = {
        "sampling_hz": {"image": 10.0, "flow": 10.0},
        "publish": {"image": True, "flow": True, "seeding_density": False},
        "log": {"image": False, "flow": False, "seeding_density": False},
        "image_topic": IMAGES_TOPIC,
        "flow_topic": FLOW_TOPIC,
        # The estimator resizes flow to 64x64 (see _FF_ESTIMATOR postprocess).
        "flow_width": 64,
        "flow_height": 64,
        "ff_estimator_config": _FF_ESTIMATOR,
        # Keep JAX off the whole GPU (the env spawns several JAX processes).
        "gpu": 0,
        "preallocate": False,
    }
    if RUN_ON_HARDWARE:
        config["image_width"] = 1156
        config["image_height"] = 904
        config["camera_config"] = {
            "camera_model": "optolution",
            "seed": 42,
            "buffer_size": 100,
            "frame_rate": 60,
            "image_height": 904,
            "image_width": 1156,
            "offset_x": 172,
            "offset_y": 168,
            "pixel_format": "Mono8",
            "triggered_mode": True,
            # Laser illumination is a detail of this camera. The port renumbers
            # across replugs, so detect it at launch rather than trust a value.
            "detect_laser_port": True,
            "laser_port": "/dev/ttyUSB2",
            "laser_name": "LDPS_ETH1",
            "laser_baud_rate": 9600,
            "laser_freq": 60,
            "laser_ener_percent": 100,
            "laser_interf": 2500,
        }
    else:
        config["image_width"] = sim_image
        config["image_height"] = sim_image
        # Sim camera: a static vortex flow turned into PIV image pairs. The
        # initial_flow lets the node run standalone (grab_image never blocks).
        config["camera_config"] = {
            "camera_model": "optolution",
            "image_width": sim_image,
            "image_height": sim_image,
            "triggered_mode": False,
            "sim_config": {
                "image_shape": [sim_image, sim_image],
                "seeding_density_range": [0.02, 0.04],
                "diameter_ranges": [[2, 4]],
                "intensity_ranges": [[120, 255]],
                "initial_flow": {"kind": "vortex", "shift": 4.0},
            },
        }
    return config


def _torque_config() -> dict[str, Any]:
    """Torque sensor config; sim emits a sine via sim_config."""
    config: dict[str, Any] = {
        "publish_torque": True,
        "log_torque": False,
        "sampling_hz": 20.0,
        "measure_hz": 50.0,
    }
    if RUN_ON_HARDWARE:
        config.update(
            port="/dev/ttyUSB0",
            baud_rate=38400,
            timeout=1,
            measure_hz=1000,
            filter_configs=[
                {"type": "ScaleFilter", "parameters": {"scale": -1.0}},
                {"type": "AverageFilter", "parameters": {"window_size": 100}},
            ],
        )
    else:
        config["sim_config"] = {"sin_freq_hz": 0.25, "sin_amplitude": 0.05}
    return config


def _maxon_config() -> dict[str, Any]:
    """Maxon actuator config (sim tracks the command; hw drives EPOS)."""
    return {
        "actuator_model": "Maxon",
        "actuation_mode": "speed",
        "device_name": "EPOS2",
        "node_id": 1,
        "protocol_stack_name": "MAXON SERIAL V2",
        "port": "/dev/ttyUSB0",
        "epos_library_path": (
            "/opt/EposCmdLib_6.8.1.0/lib/x86_64/libEposCmd.so.6.8.1.0"
        ),
        "max_actuation_speed": 500.0,
        "counts_per_rev": 2560,
        "n_actuators": 1,
        # Stream feedback so the viewer can overlay it on the command.
        "publish_feedback": True,
        "log_feedback": False,
        "sampling_hz": 20.0,
    }


def _apisqueen_config() -> dict[str, Any]:
    """Apisqueen ESC config (3 propellers; command is throttle in [-1, 1])."""
    return {
        "actuator_model": "Apisqueen",
        "actuation_mode": "speed",
        "n_actuators": 3,
        "max_actuation_speed": 1.0,  # command IS the throttle fraction
        "baud_rate": 115200,
        # The ESC reports RPM, not throttle, so an overlay is meaningless --
        # don't publish feedback. The port renumbers, so detect it (matches by
        # USB VID/PID; sim ignores it).
        "detect_port": True,
        "port": "/dev/ttyACM1",
        "publish_feedback": False,
        "log_feedback": False,
    }


def build_components() -> list[ComponentSpec]:
    """v0 components: vision, torque, the Maxon cylinder, and the props."""
    return [
        ComponentSpec(
            name=VISION,
            type="vision",
            launch_fn_name="launch_camera",
            config=_vision_config(),
            port=2003,
            data_topics={"images": IMAGES_TOPIC, "flow": FLOW_TOPIC},
        ),
        ComponentSpec(
            name=TORQUE,
            type="torque",
            launch_fn_name="launch_torque_sensor",
            config=_torque_config(),
            port=2004,
            data_topics={"value": TORQUE_TOPIC},
            observe_topics=[TORQUE_TOPIC],
        ),
        ComponentSpec(
            name=MAXON,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=_maxon_config(),
            port=2002,
            data_topics={"feedback": MAXON_FEEDBACK_TOPIC},
            action_topic=MAXON_ACTION_TOPIC,
        ),
        ComponentSpec(
            name=APISQUEEN,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=_apisqueen_config(),
            port=2005,
            # No feedback published (ESC reports RPM, not the throttle command).
            action_topic=APISQUEEN_ACTION_TOPIC,
        ),
    ]


def build_agents() -> list[AgentSpec]:
    """Sine agents: the Maxon (150 RPM @ 1 Hz) and props (constant -0.25)."""
    return [
        AgentSpec(
            agent_id=AGENT_ID,
            config={
                "action_topic": MAXON_ACTION_TOPIC,
                "n_actuators": 1,
                "motor_ids": [1],
                # 150 RPM amplitude, normalized by the 500 RPM max, at 1 Hz.
                "amp": _MAXON_SINE_RPM / _MAXON_MAX_RPM,
                "freq_hz": 1.0,
                "bias": 0.0,
            },
            obs_spec=[TORQUE_TOPIC],
        ),
        AgentSpec(
            agent_id=PROP_AGENT_ID,
            config={
                "action_topic": APISQUEEN_ACTION_TOPIC,
                "n_actuators": 3,
                "motor_ids": [0, 1, 2],
                # Constant -0.25 throttle on all three props (freq 0 => static).
                "amp": 0.0,
                "freq_hz": 0.0,
                "bias": _PROP_THROTTLE,
            },
            obs_spec=[TORQUE_TOPIC],
        ),
    ]


def viewer_config_path() -> str:
    """Path to the v0 viewer config."""
    return str(_CFG_DIR / "viewer.yaml")
