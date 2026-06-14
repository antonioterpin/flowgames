"""Setup-v1 component specs for the viewer demo (sim and hardware).

v1 = six MyActuator CAN motors on one channel: three spinning cylinders
(ids 1-3) and three propellers (ids 30-32), plus the PIV camera and laser. One
sine agent drives all six with per-motor parameters: cylinders run a 150 RPM
sinusoid at 0.5 / 1.0 / 1.25 Hz (zero bias), propellers hold a constant 200 RPM
bias (zero amplitude), each normalized by the actuator's ``max_actuation_speed``
(350 RPM). The same list runs in sim or on hardware -- ``FLOWGAMES_SIM`` selects
each node's backend; only the camera backend and the laser differ.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from experiments.common.viewer_demo import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    AgentSpec,
    ComponentSpec,
    build_vision_config,
)
from flowgames.settings import RUN_ON_HARDWARE

_CFG_DIR = Path(__file__).resolve().parent / "configs"

# Pipeline rate (Hz): sim is FLOWGAMES_SIM_HZ-tunable; hardware keeps 30.
_RATE_HZ = (
    30.0
    if RUN_ON_HARDWARE
    else float(os.environ.get("FLOWGAMES_SIM_HZ", "30.0"))
)

# --- Topics published on the bus (tapped by the viewer) ----------------------
MYACTUATOR_FEEDBACK_TOPIC = "/myactuator/feedback"
MYACTUATOR_ACTION_TOPIC = "/myactuator/action"

# --- Node names / agent id ---------------------------------------------------
VISION = "vision"
MYACTUATOR = "myactuator"
AGENT_ID = "sine"

# --- Motor layout and normalization ------------------------------------------
# Cylinders 1-3 (sinusoid), propellers 30-32 (constant). One node, one CAN bus.
_CYL_IDS = [1, 2, 3]
_PROP_IDS = [30, 31, 32]
_MOTOR_IDS = _CYL_IDS + _PROP_IDS
# Normalizer: commands are in [-1, 1] = rpm / max_actuation_speed.
_MAX_RPM = 350.0
_CYL_SINE_RPM = 150.0  # cylinder sinusoid amplitude
_CYL_FREQS_HZ = [0.5, 1.0, 1.25]  # one per cylinder
_PROP_BIAS_RPM = 200.0  # constant propeller bias


def _myactuator_config() -> dict[str, Any]:
    """MyActuator node config (sim tracks the command; hw drives the CAN bus).

    All six motors share one node / CAN channel. ``bitrate`` is omitted to use
    the ``CanBitrate.RATE_1M`` default. ``n_actuators`` is intentionally absent
    -- MyActuator derives the motor count from ``motor_ids`` and would warn-and-
    drop that key.
    """
    return {
        "actuator_model": "MyActuator",
        "actuation_mode": "speed",
        # On hardware, auto-detect the Kvaser channel (physical-first) -- a
        # hard-coded index is unreliable when a virtual channel precedes the
        # physical one. ``channel`` is the sim/no-detect fallback.
        "channel": 0,
        "detect_channel": True,
        "motor_ids": list(_MOTOR_IDS),
        "max_actuation_speed": _MAX_RPM,  # scalar -> broadcast to all 6
        # Stream feedback so the viewer can plot per-motor measured speed, and
        # log it so timing/dt_pub_feedback_s reaches goggles + W&B.
        # NOTE: sim feedback is the normalized command ([-1, 1]); hw feedback is
        # measured RPM. The viewer feedback panels read normalized in sim, RPM
        # on hardware (commanded is always normalized).
        "publish_feedback": True,
        "log_feedback": True,
        "sampling_hz": _RATE_HZ,
    }


def build_components() -> list[ComponentSpec]:
    """v1 components: camera + laser, and the 6-motor MyActuator node."""
    return [
        ComponentSpec(
            name=VISION,
            type="vision",
            launch_fn_name="launch_camera",
            # Sim camera self-paces pair generation at the pipeline rate (small
            # jitter) like a real camera, so the pipeline is sensor-paced.
            config=build_vision_config(
                image_hz=_RATE_HZ, flow_hz=_RATE_HZ, sim_frame_jitter_s=0.002
            ),
            port=2003,
            data_topics={"images": IMAGES_TOPIC, "flow": FLOW_TOPIC},
        ),
        ComponentSpec(
            name=MYACTUATOR,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=_myactuator_config(),
            port=2002,
            data_topics={"feedback": MYACTUATOR_FEEDBACK_TOPIC},
            action_topic=MYACTUATOR_ACTION_TOPIC,
        ),
    ]


def build_agents() -> list[AgentSpec]:
    """One sine agent driving all six motors with per-motor parameters."""
    amp = [_CYL_SINE_RPM / _MAX_RPM] * 3 + [0.0] * 3
    freq_hz = [*_CYL_FREQS_HZ, 0.0, 0.0, 0.0]
    bias = [0.0] * 3 + [_PROP_BIAS_RPM / _MAX_RPM] * 3
    return [
        AgentSpec(
            agent_id=AGENT_ID,
            config={
                "action_topic": MYACTUATOR_ACTION_TOPIC,
                "n_actuators": len(_MOTOR_IDS),
                "motor_ids": list(_MOTOR_IDS),
                "amp": amp,
                "freq_hz": freq_hz,
                "bias": bias,
                "rate_hz": _RATE_HZ,  # command loop at the pipeline rate
            },
            obs_spec=[],
        ),
    ]


def viewer_config_path() -> str:
    """Path to the v1 viewer config."""
    return str(_CFG_DIR / "viewer.yaml")
