"""Setup-v0 component specs for the viewer demo (sim and hardware).

v0 = a single Maxon-driven cylinder, one torque sensor, and the PIV camera. The
configs branch on ``FLOWGAMES_SIM`` (via ``RUN_ON_HARDWARE``) only where sim and
hardware genuinely differ -- the camera backend and the laser. Everything else
(topics, rates, the agent) is shared, so v1 specializes by swapping this list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import goggles as gg

from experiments.viewer_demo.common import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    AgentSpec,
    ComponentSpec,
    build_vision_config,
)
from flowgames.settings import RUN_ON_HARDWARE

_CFG_DIR = Path(__file__).resolve().parent / "configs"

# --- Topics published on the bus (tapped by the viewer) ----------------------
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

# Actuation-side publishers (torque, Maxon feedback) run at this rate.
_ACTUATION_HZ = 20.0

# Camera acquisition rate (image pairs per second) for this demo. The flow
# rate follows from it -- one field per pair, frames at twice the flow
# rate. An independent setting in sim and on hardware alike.
_CAMERA_PAIR_HZ = 20.0

# Rate-stress only: the sim camera generates pairs this much faster than the
# publish demand. The publish grid drops overdue slots rather than bursting,
# so a camera pacing at exactly the demanded rate starves slots whenever its
# sleep overshoots; the margin keeps a fresh pair waiting at every slot --
# like hardware, where the sensor runs faster than the publish rate.
_SIM_CAMERA_HEADROOM = 1.25

# Maxon cylinder: 150 RPM amplitude sinusoid at 1 Hz, normalized by its
# max_actuation_speed (500 RPM) -> 0.3.
_MAXON_MAX_RPM = 500.0
_MAXON_SINE_RPM = 150.0
# Apisqueen propellers: constant -0.25 (the agreed safety cap, |v| <= 0.25).
_PROP_THROTTLE = -0.25


def _torque_config() -> dict[str, Any]:
    """Torque sensor config; sim emits a sine via sim_config."""
    config: dict[str, Any] = {
        "publish_torque": True,
        "log_torque": False,
        "sampling_hz": _ACTUATION_HZ,
        "measure_hz": 50.0,
    }
    if RUN_ON_HARDWARE:
        config.update(
            # The amp's /dev/ttyUSB* index renumbers across replugs, so it is
            # pinned by USB identity at launch; `port` applies when detection
            # is unavailable.
            detect_port=True,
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
        # EPOS D2XX port name, not a device path; detection resolves it
        # through the EPOS library at launch.
        "detect_port": True,
        "port": "USB0",
        "epos_library_path": (
            "/opt/EposCmdLib_6.8.1.0/lib/x86_64/libEposCmd.so.6.8.1.0"
        ),
        "max_actuation_speed": 500.0,
        "counts_per_rev": 2560,
        "n_actuators": 1,
        # Stream feedback so the viewer can overlay it on the command.
        "publish_feedback": True,
        "log_feedback": False,
        "sampling_hz": _ACTUATION_HZ,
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


def build_components(
    topic_hz: float | None = None,
    ground_truth_flow: bool = False,
) -> list[ComponentSpec]:
    """v0 components: vision, torque, the Maxon cylinder, and the props.

    Args:
        topic_hz: Run every publisher at this rate (a sim rate-stress run,
            e.g. 100 Hz for issue #107's acceptance bar) instead of the
            defaults: actuation at ``_ACTUATION_HZ``, the camera at
            ``_CAMERA_PAIR_HZ``. The flow rate then shows what the
            configured estimator sustains at that demand.
        ground_truth_flow: Publish the sim camera's known flow instead of
            estimating it (zero latency), so a rate-stress run measures the
            pipeline rather than estimation compute. Sim only.

    Returns:
        The component specs, ready for :func:`run_demo`.
    """
    vision_hz = topic_hz if topic_hz is not None else _CAMERA_PAIR_HZ
    vision_config = build_vision_config(
        image_hz=vision_hz,
        flow_hz=vision_hz,
        sim_frame_rate=(
            _SIM_CAMERA_HEADROOM * topic_hz if topic_hz is not None else None
        ),
        ground_truth_flow=ground_truth_flow,
    )
    torque_config = _torque_config()
    maxon_config = _maxon_config()
    if topic_hz is not None:
        torque_config["sampling_hz"] = topic_hz
        # The sim sensor must sample faster than it publishes.
        torque_config["measure_hz"] = max(
            2.0 * topic_hz, torque_config["measure_hz"]
        )
        maxon_config["sampling_hz"] = topic_hz
    return [
        ComponentSpec(
            name=VISION,
            type="vision",
            launch_fn_name="launch_camera",
            config=vision_config,
            port=2003,
            data_topics={"images": IMAGES_TOPIC, "flow": FLOW_TOPIC},
        ),
        ComponentSpec(
            name=TORQUE,
            type="torque",
            launch_fn_name="launch_torque_sensor",
            config=torque_config,
            port=2004,
            data_topics={"value": TORQUE_TOPIC},
            observe_topics=[TORQUE_TOPIC],
        ),
        ComponentSpec(
            name=MAXON,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=maxon_config,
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


# Pull-rate headroom over the fastest topic: the env's freshness protocol
# delivers at most one fresh sample per poll, so the measured topic rate is
# capped by the pull rate; the margin absorbs poll-gap jitter.
PULL_HEADROOM = 1.6


def build_viewer_config(
    topic_hz: float | None = None,
) -> str | dict[str, Any]:
    """Viewer config for the demo, rate-adjusted for a rate-stress run.

    Args:
        topic_hz: The rate every publisher runs at (see
            :func:`build_components`); the viewer pull rate is raised to
            ``PULL_HEADROOM`` times it. None keeps the shipped config.

    Returns:
        The shipped config path, or a dict with ``pull_hz`` raised.
    """
    if topic_hz is None:
        return viewer_config_path()
    config = dict(gg.load_configuration(viewer_config_path()))
    config["pull_hz"] = PULL_HEADROOM * topic_hz
    return config
