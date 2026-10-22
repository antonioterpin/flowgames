"""Setup-v0 component specs for the viewer demo (sim and hardware).

v0 = a single Maxon-driven cylinder, one torque sensor, and the PIV camera.
Every node config is composed from the shared component files plus the demo's
own values in ``configs/config.yaml``, with the run's overrides applied as
config edits. No backend selection happens here: each component picks its
hardware or simulated backend when it loads. v1 specializes by swapping this
component list.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.shared.composition import deep_merge, load_shared_config
from experiments.viewer_demo.common import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    AgentSpec,
    ComponentSpec,
    load_vision_config,
    pull_hz_for,
)
from experiments.viewer_demo.common.vision import (
    apply_ground_truth_flow,
    apply_log_full_s,
)
from flowgames.actuation.units import overlay_scales
from flowgames.local_config import prune_nulls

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

# Maxon cylinder: 150 RPM amplitude sinusoid at 1 Hz, normalized by the
# configured max_actuation_speed.
_MAXON_SINE_RPM = 150.0
# Apisqueen propellers: constant +0.23 normalized throttle.
_PROP_THROTTLE = 0.23


def _section(config: dict[str, Any], name: str) -> dict[str, Any]:
    """One component's override section of the demo config.

    Null-valued keys are dropped before the merge, so the demo config can
    declare a component key as overridable while a run that leaves it null
    keeps the shared config's value.

    Args:
        config: The resolved demo config.
        name: The component's section key.

    Returns:
        The section as a dict; absent or null sections are empty.
    """
    section = config.get(name)
    if not isinstance(section, dict):
        return {}
    pruned = prune_nulls(dict(section))
    assert isinstance(pruned, dict), "Pruning a mapping yields a mapping."
    return pruned


def _component_config(
    shared_name: str, config: dict[str, Any], section: str
) -> dict[str, Any]:
    """A component config: the shared file with the demo's edits applied.

    Args:
        shared_name: File stem of the shared component config.
        config: The resolved demo config.
        section: The demo config section overlaid on the shared file.

    Returns:
        The merged component config.
    """
    return deep_merge(
        load_shared_config(shared_name), _section(config, section)
    )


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
    vision_rates = dict(load_shared_config("vision")["sampling_hz"])
    rates = {
        "torque": float(load_shared_config("torque_sensor")["sampling_hz"]),
        "maxon": float(load_shared_config("maxon")["sampling_hz"]),
        "myactuator": float(load_shared_config("myactuator")["sampling_hz"]),
        "image": float(vision_rates["image"]),
        "flow": float(vision_rates["flow"]),
    }
    if topic_hz is not None:
        if topic_hz <= 0:
            raise ValueError(f"topic_hz must be positive, got {topic_hz}.")
        return {key: float(topic_hz) for key in rates}
    return rates


def build_components(config: dict[str, Any]) -> list[ComponentSpec]:
    """v0 components: vision, torque, the Maxon cylinder, and the props.

    Every node config is the shared component file, overlaid with the demo
    config's matching section, with the run's overrides applied as edits:
    ``topic_hz`` writes every rate, ``ground_truth_flow`` the estimator,
    ``log_full_s`` the capture period.

    Args:
        config: The resolved demo config (see ``configs/config.yaml``).

    Returns:
        The component specs, ready for :func:`run_demo`.
    """
    topic_hz = (
        float(config["topic_hz"])
        if config.get("topic_hz") is not None
        else None
    )
    rates = _component_rates(topic_hz)

    vision_config = load_vision_config(_section(config, "vision"))
    vision_config["sampling_hz"] = {
        "image": rates["image"],
        "flow": rates["flow"],
    }
    if config.get("ground_truth_flow"):
        apply_ground_truth_flow(vision_config)
    if config.get("log_full_s"):
        apply_log_full_s(vision_config, float(config["log_full_s"]))

    torque_config = _component_config("torque_sensor", config, "torque")
    torque_config["sampling_hz"] = rates["torque"]
    maxon_config = _component_config("maxon", config, "maxon")
    maxon_config["sampling_hz"] = rates["maxon"]
    apisqueen_config = _component_config("apisqueen", config, "apisqueen")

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
            config=apisqueen_config,
            port=int(os.environ.get(APISQUEEN_PORT_ENV, "2005")),
            # No feedback published (ESC reports RPM, not the throttle command).
            action_topic=APISQUEEN_ACTION_TOPIC,
        ),
    ]


def _maxon_max_rpm(config: dict[str, Any]) -> float:
    """The Maxon speed cap the run configures, in RPM.

    Args:
        config: The resolved demo config.

    Returns:
        The configured ``max_actuation_speed``.
    """
    return float(
        _component_config("maxon", config, "maxon")["max_actuation_speed"]
    )


def build_agents(config: dict[str, Any]) -> list[AgentSpec]:
    """Open-loop sine agents, commanding at the publishers' rate.

    They read nothing, so they declare no measurement: the assembler gates
    them on the environment clock instead (see :func:`run_demo`). The sine
    amplitude normalizes by the configured Maxon speed cap.

    Args:
        config: The resolved demo config (see ``configs/config.yaml``).

    Returns:
        The agent specs, ready for :func:`run_demo`.
    """
    topic_hz = (
        float(config["topic_hz"])
        if config.get("topic_hz") is not None
        else None
    )
    rate_hz = _component_rates(topic_hz)["maxon"]
    return [
        AgentSpec(
            agent_id=AGENT_ID,
            config={
                "action_topic": MAXON_ACTION_TOPIC,
                "n_actuators": 1,
                "motor_ids": [1],
                "amp": float(config.get("cylinder_sine_rpm", _MAXON_SINE_RPM))
                / _maxon_max_rpm(config),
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
                # Constant +0.23 throttle on all three props (freq 0 => static).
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


def build_viewer_config(config: dict[str, Any]) -> dict[str, Any]:
    """Viewer config for the demo, rate-adjusted for a rate-stress run.

    The Maxon panel plots on the commanded ``[-1, 1]`` axis: the command
    arrives normalized and the feedback in RPM on both backends, so the
    feedback series gets the normalized-axis scale of
    :mod:`flowgames.actuation.units` (injected here -- the viewer YAML
    does not know the motor's cap).

    Args:
        config: The resolved demo config; ``topic_hz`` raises the pull rate
            with the freshness headroom, the vision publish flags select
            streams, ``viewer_port`` overrides the HTTP port.

    Returns:
        The viewer config dict, ready for the demo runner.
    """
    topic_hz = (
        float(config["topic_hz"])
        if config.get("topic_hz") is not None
        else None
    )
    viewer = dict(gg.load_configuration(viewer_config_path()))
    viewer["pull_hz"] = pull_hz_for(max(_component_rates(topic_hz).values()))
    publish = dict(
        load_vision_config(_section(config, "vision")).get("publish", {})
    )
    selected_topics = {
        topic
        for topic, enabled in (
            (IMAGES_TOPIC, publish.get("image")),
            (FLOW_TOPIC, publish.get("flow")),
        )
        if enabled
    }
    viewer["streams"] = [
        stream
        for stream in viewer.get("streams", [])
        if stream.get("topic") in selected_topics
    ]
    if config.get("viewer_port") is not None:
        viewer["port"] = int(config["viewer_port"])
    _, fb_scale = overlay_scales(_maxon_max_rpm(config), normalized_axis=True)
    for panel in viewer.get("panels", []):
        for series in panel.get("series", []):
            if series.get("topic") == MAXON_FEEDBACK_TOPIC:
                series["scale"] = fb_scale
    return viewer
