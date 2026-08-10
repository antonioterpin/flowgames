"""Setup-v0 component specs for the viewer demo (sim and hardware).

v0 = a single Maxon-driven cylinder, one torque sensor, and the PIV camera. The
configs branch on ``FLOWGAMES_SIM`` (via ``RUN_ON_HARDWARE``) only where sim and
hardware genuinely differ -- the camera backend and the laser. Everything else
(topics, rates, the agent) is shared, so v1 specializes by swapping this list.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.viewer_demo.common import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    AgentSpec,
    ComponentSpec,
    build_vision_config,
    pull_hz_for,
)
from experiments.viewer_demo.common.vision import Shape, VisionMode
from flowgames.actuation.units import overlay_scales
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

ENV_PORT_ENV = "FLOWGAMES_ENVIRONMENT_PORT"
AGENT_RPC_PORT_ENV = "FLOWGAMES_AGENT_RPC_PORT"
VISION_PORT_ENV = "FLOWGAMES_VISION_PORT"
TORQUE_PORT_ENV = "FLOWGAMES_TORQUE_PORT"
MAXON_PORT_ENV = "FLOWGAMES_MOTORS_PORT"
APISQUEEN_PORT_ENV = "FLOWGAMES_PROPULSION_CONTROLLER_PORT"


# Maxon cylinder: 150 RPM amplitude sinusoid at 1 Hz, normalized by its
# max_actuation_speed (500 RPM) -> 0.3.
_MAXON_MAX_RPM = 500.0
_MAXON_SINE_RPM = 150.0
# Apisqueen propellers: constant -0.25 (the agreed safety cap, |v| <= 0.25).
_PROP_THROTTLE = -0.25


def _torque_config(sampling_hz: float) -> dict[str, Any]:
    """Torque sensor config; sim emits a sine via sim_config."""
    config: dict[str, Any] = {
        "publish_torque": True,
        # Log so timing/torque/dt_pub_torque_s reaches goggles + W&B (and
        # the timing self-test can judge the publish cadence).
        "log_torque": True,
        "sampling_hz": sampling_hz,
        # The amp's datarate.
        "measure_hz": 1000,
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
            filter_configs=[
                {"type": "ScaleFilter", "parameters": {"scale": -1.0}},
                {"type": "AverageFilter", "parameters": {"window_size": 100}},
            ],
        )
    else:
        config["sim_config"] = {"sin_freq_hz": 0.25, "sin_amplitude": 0.05}
    return config


def _maxon_config(sampling_hz: float) -> dict[str, Any]:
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
        "max_actuation_speed": _MAXON_MAX_RPM,
        "counts_per_rev": 2560,
        "n_actuators": 1,
        # Stream feedback so the viewer can overlay it on the command, and
        # log it so timing/maxon/dt_pub_feedback_s reaches goggles + W&B
        # (the timing self-test judges that cadence).
        "publish_feedback": True,
        "log_feedback": True,
        "sampling_hz": sampling_hz,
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


_SHARED_CFG_DIR = Path(__file__).resolve().parents[2] / "shared" / "configs"


def _component_rates(topic_hz: float | None) -> dict[str, float]:
    """Publish rates, each from the component's own shared config.

    A component's rate belongs to the component, so a run paces itself
    the moment its components are instantiated.

    Args:
        topic_hz: Override every rate with this value, or None to keep
            what each component config declares.

    Returns:
        Mapping of component key to its publish rate in Hz.

    Raises:
        ValueError: If ``topic_hz`` is not positive.
    """

    def _rate(name: str, key: str = "sampling_hz") -> float:
        config = gg.load_configuration(str(_SHARED_CFG_DIR / f"{name}.yaml"))
        return float(config[key])

    rates = {
        "torque": _rate("torque_sensor"),
        "maxon": _rate("maxon"),
        "myactuator": _rate("myactuator"),
        "image": _rate("vision", "image_hz"),
        "flow": _rate("vision", "flow_hz"),
    }
    if topic_hz is not None:
        if topic_hz <= 0:
            raise ValueError(f"topic_hz must be positive, got {topic_hz}.")
        return {key: float(topic_hz) for key in rates}
    return rates


def build_components(
    image_shape: Shape | None,
    topic_hz: float | None = None,
    ground_truth_flow: bool = False,
    log_full_s: float | None = None,
    vision_mode: VisionMode = "images_flow",
    vision_gpu: int = 0,
) -> list[ComponentSpec]:
    """v0 components: vision, torque, the Maxon cylinder, and the props.

    Every rate comes from the component's own shared config.

    Args:
        image_shape: ``(height, width)`` the vision pipeline runs at --
            camera acquisition, the flow estimator's input, and both
            published payloads (see :func:`build_vision_config`). ``None``
            takes the shapes from the shared camera config.
        topic_hz: Override every component's rate with this
            value (a backend-independent override, e.g. 100 Hz). The flow rate
            then shows what the configured
            estimator sustains at that demand.
        ground_truth_flow: Publish the sim camera's known flow instead of
            estimating it (zero latency), so a rate-stress run measures the
            pipeline rather than estimation compute. Sim only.
        log_full_s: Optional period (seconds) for the camera node's
            full-payload capture of the PIV pair and the flow estimate;
            ``None``/``0`` disables it (see ``build_vision_config``).
        vision_mode: Select image publication, flow publication, or both.
        vision_gpu: GPU device used by the vision component.

    Returns:
        The component specs, ready for :func:`run_demo`.
    """
    rates = _component_rates(topic_hz)
    vision_config = build_vision_config(
        image_hz=rates["image"],
        flow_hz=rates["flow"],
        ground_truth_flow=ground_truth_flow,
        log_full_s=log_full_s,
        image_shape=image_shape,
        vision_mode=vision_mode,
        gpu=vision_gpu,
    )
    torque_config = _torque_config(sampling_hz=rates["torque"])
    maxon_config = _maxon_config(sampling_hz=rates["maxon"])
    return [
        ComponentSpec(
            name=VISION,
            type="vision",
            launch_fn_name="launch_camera",
            config=vision_config,
            port=int(os.environ.get(VISION_PORT_ENV, "2003")),
            data_topics={"images": IMAGES_TOPIC, "flow": FLOW_TOPIC},
        ),
        ComponentSpec(
            name=TORQUE,
            type="torque",
            launch_fn_name="launch_torque_sensor",
            config=torque_config,
            port=int(os.environ.get(TORQUE_PORT_ENV, "2004")),
            data_topics={"value": TORQUE_TOPIC},
            observe_topics=[TORQUE_TOPIC],
        ),
        ComponentSpec(
            name=MAXON,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=maxon_config,
            port=int(os.environ.get(MAXON_PORT_ENV, "2002")),
            data_topics={"feedback": MAXON_FEEDBACK_TOPIC},
            action_topic=MAXON_ACTION_TOPIC,
        ),
        ComponentSpec(
            name=APISQUEEN,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=_apisqueen_config(),
            port=int(os.environ.get(APISQUEEN_PORT_ENV, "2005")),
            # No feedback published (ESC reports RPM, not the throttle command).
            action_topic=APISQUEEN_ACTION_TOPIC,
        ),
    ]


def build_agents(topic_hz: float | None = None) -> list[AgentSpec]:
    """Open-loop sine agents, commanding at the publishers' rate.

    They read nothing, so they declare no measurement: the assembler gates
    them on the environment clock instead (see :func:`run_demo`).

    Args:
        topic_hz: Override every component's rate with this value (see
            :func:`build_components`); None keeps the configured rates.

    Returns:
        The agent specs, ready for :func:`run_demo`.
    """
    rate_hz = _component_rates(topic_hz)["maxon"]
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
                "command_hz": rate_hz,
            },
            obs_spec=[],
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
                "command_hz": rate_hz,
            },
            obs_spec=[],
        ),
    ]


def expected_timing(topic_hz: float | None = None) -> dict[str, float]:
    """Expected publish periods per timing series, for the timing self-test.

    One entry per publisher the demo runs: the vision node's image and
    flow streams, the torque sensor, and the Maxon feedback. The
    apisqueen node publishes no feedback (ESC reports RPM, command is
    throttle), so it has no cadence to judge.

    Args:
        topic_hz: The rate every publisher runs at (see
            :func:`build_components`); None keeps the configured rates.

    Returns:
        Mapping of ``timing/...`` series name to its expected period (s).
    """
    rates = _component_rates(topic_hz)
    return {
        f"timing/{VISION}/dt_pub_img_s": 1.0 / rates["image"],
        f"timing/{VISION}/dt_pub_flow_s": 1.0 / rates["flow"],
        f"timing/{TORQUE}/dt_pub_torque_s": 1.0 / rates["torque"],
        f"timing/{MAXON}/dt_pub_feedback_s": 1.0 / rates["maxon"],
    }


def viewer_config_path() -> str:
    """Path to the v0 viewer config."""
    return str(_CFG_DIR / "viewer.yaml")


def build_viewer_config(
    topic_hz: float | None = None,
    *,
    vision_mode: VisionMode = "images_flow",
    port: int | None = None,
) -> dict[str, Any]:
    """Viewer config for the demo, rate-adjusted for a rate-stress run.

    The Maxon panel plots on the commanded ``[-1, 1]`` axis: the command
    arrives normalized and the feedback in RPM on both backends, so the
    feedback series gets the normalized-axis scale of
    :mod:`flowgames.actuation.units` (injected here -- the viewer YAML
    does not know the motor's cap).

    Args:
        topic_hz: The rate every publisher runs at (see
            :func:`build_components`); the viewer pull rate is raised to
            ``PULL_HEADROOM`` times it. None keeps the configured pull rate.
        vision_mode: Select the image stream, flow stream, or both.
        port: Optional HTTP-port override.

    Returns:
        The viewer config dict, ready for the demo runner.
    """
    config = dict(gg.load_configuration(viewer_config_path()))
    config["pull_hz"] = pull_hz_for(max(_component_rates(topic_hz).values()))
    selected_topics = {
        "images": {IMAGES_TOPIC},
        "flow": {FLOW_TOPIC},
        "images_flow": {IMAGES_TOPIC, FLOW_TOPIC},
    }[vision_mode]
    config["streams"] = [
        stream
        for stream in config.get("streams", [])
        if stream.get("topic") in selected_topics
    ]
    if port is not None:
        config["port"] = port
    _, fb_scale = overlay_scales(_MAXON_MAX_RPM, normalized_axis=True)
    for panel in config.get("panels", []):
        for series in panel.get("series", []):
            if series.get("topic") == MAXON_FEEDBACK_TOPIC:
                series["scale"] = fb_scale
    return config
