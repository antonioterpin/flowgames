"""Setup-v1 component specs for the viewer demo (sim and hardware).

v1 = MyActuator CAN motors on one channel -- spinning cylinders (sinusoid,
zero bias) and propellers (constant bias, zero amplitude) -- plus the PIV
camera and laser. The motor layout (ids, per-cylinder frequencies, RPM
values, active cylinder count) lives in ``configs/motors.yaml``; one sine
agent drives every motor with per-motor parameters normalized by the
actuator's ``max_actuation_speed``. Every node config is composed from the
shared component files; ``--topic-hz`` writes every rate. No backend
selection happens here: each component picks its hardware or simulated
backend when it loads.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import goggles as gg

from experiments.viewer_demo.shared import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    AgentSpec,
    ComponentSpec,
    load_vision_config,
    pull_hz_for,
)
from experiments.viewer_demo.shared.component_rates import component_rates
from experiments.viewer_demo.shared.vision import (
    apply_ground_truth_flow,
    apply_log_full_s,
)
from flowgames.actuation.units import overlay_scales

_CFG_DIR = Path(__file__).resolve().parent / "configs"
_RATE_COMPONENTS = {"myactuator": "myactuator"}

# --- Topics published on the bus (tapped by the viewer) ----------------------
MYACTUATOR_FEEDBACK_TOPIC = "/myactuator/feedback"
MYACTUATOR_ACTION_TOPIC = "/myactuator/action"

# --- Node names / agent id ---------------------------------------------------
VISION = "vision"
MYACTUATOR = "myactuator"
AGENT_ID = "sine"
ENV_PORT_ENV = "FLOWGAMES_VIEWER_V1_ENV_PORT"
MYACTUATOR_PORT_ENV = "FLOWGAMES_VIEWER_V1_MYACTUATOR_PORT"
VISION_PORT_ENV = "FLOWGAMES_VIEWER_V1_VISION_PORT"
AGENT_RPC_PORT_ENV = "FLOWGAMES_VIEWER_V1_AGENT_RPC_PORT"


def _load_motors(
    cylinders: int | None,
    cylinder_ids: list[int] | None = None,
    propeller_ids: list[int] | None = None,
    motor_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Motor layout from ``configs/motors.yaml``.

    Args:
        cylinders: Override the configured active cylinder count, or None
            to keep the file's value (all the given ids when
            ``cylinder_ids`` is set).
        cylinder_ids: Replace the file's cylinder CAN ids; the sinusoid
            frequencies are assigned to them by position from the file's
            table. None keeps the file's ids.
        propeller_ids: Replace the file's propeller CAN ids. None keeps
            the file's ids.
        motor_config: Resolved Hydra motor table; None loads the bench file.

    Returns:
        The layout with the cylinder tables sliced to the active count.

    Raises:
        ValueError: If the active count is outside the cylinder table,
            more cylinder ids are given than the table has frequencies,
            or the driven CAN ids are not unique.
    """
    layout = dict(
        gg.load_configuration(str(_CFG_DIR / "motors.yaml"))
        if motor_config is None
        else motor_config
    )
    freqs = [float(f) for f in layout["cylinder_freqs_hz"]]
    if cylinder_ids is None:
        ids = [int(i) for i in layout["cylinder_ids"]]
        default_count = layout["cylinders"]
    else:
        ids = [int(i) for i in cylinder_ids]
        default_count = len(ids)
    if len(ids) > len(freqs):
        raise ValueError(
            f"got {len(ids)} cylinder ids but configs/motors.yaml has "
            f"only {len(freqs)} frequencies to assign them"
        )
    amplitudes = layout["cylinder_sine_rpm"]
    if isinstance(amplitudes, (int, float)):
        amplitudes = [float(amplitudes)] * len(ids)
    else:
        amplitudes = [float(rpm) for rpm in amplitudes]
    if len(amplitudes) < len(ids):
        raise ValueError(
            "cylinder_sine_rpm must have one amplitude per cylinder"
        )
    count = int(cylinders if cylinders is not None else default_count)
    if not 1 <= count <= len(ids):
        raise ValueError(f"cylinders must be within 1..{len(ids)}, got {count}")
    props = [
        int(i)
        for i in (
            propeller_ids
            if propeller_ids is not None
            else layout["propeller_ids"]
        )
    ]
    driven = ids[:count] + props
    if len(set(driven)) != len(driven):
        raise ValueError(f"motor CAN ids must be unique, got {driven}")
    return {
        "cylinder_ids": ids[:count],
        "cylinder_freqs_hz": freqs[:count],
        "propeller_ids": props,
        "max_rpm": float(layout["max_rpm"]),
        "cylinder_sine_rpm": amplitudes[:count],
        "propeller_bias_rpms": layout["propeller_bias_rpms"],
    }


def _myactuator_config(
    motors: dict[str, Any], rate_hz: float
) -> dict[str, Any]:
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
        "motor_ids": motors["cylinder_ids"] + motors["propeller_ids"],
        "max_actuation_speed": motors["max_rpm"],  # scalar -> broadcast
        # Stream feedback so the viewer can plot per-motor measured speed, and
        # log it so timing/dt_pub_feedback_s reaches goggles + W&B.
        # Feedback is the measured speed in RPM on both backends (see
        # flowgames.actuation.units); commanded is always normalized.
        "publish_feedback": True,
        "log_feedback": True,
        "sampling_hz": rate_hz,
    }


def build_components(
    cylinders: int | None = None,
    topic_hz: float | None = None,
    ground_truth_flow: bool = False,
    log_full_s: float | None = None,
    cylinder_ids: list[int] | None = None,
    propeller_ids: list[int] | None = None,
    motor_config: Mapping[str, Any] | None = None,
) -> list[ComponentSpec]:
    """v1 components: camera + laser, and the MyActuator node.

    Args:
        cylinders: Active cylinder count (see ``configs/motors.yaml``);
            None keeps the configured value.
        topic_hz: Override every rate with this value (a
            backend-independent override, e.g. 100 Hz). The flow rate then
            shows what the configured estimator sustains at that demand.
        ground_truth_flow: Publish the sim camera's known flow instead of
            estimating it (zero latency), so a rate-stress run measures the
            pipeline rather than estimation compute. Sim only.
        log_full_s: Optional period (seconds) for the camera node's
            full-payload capture of the PIV pair and the flow estimate;
            ``None``/``0`` disables it.
        cylinder_ids: Cylinder CAN ids to drive instead of the configured
            table (see :func:`_load_motors`); None keeps the file's ids.
        propeller_ids: Propeller CAN ids to drive instead of the
            configured ones; None keeps the file's ids.
        motor_config: Resolved Hydra motor table; None loads the bench file.

    Returns:
        The component specs, ready for :func:`run_demo`.
    """
    motors = _load_motors(
        cylinders,
        cylinder_ids=cylinder_ids,
        propeller_ids=propeller_ids,
        motor_config=motor_config,
    )
    rates = component_rates(topic_hz, _RATE_COMPONENTS)
    vision_config = load_vision_config(
        {
            # Resize estimator input to 512x512 and publish a 16x16 flow grid.
            "flow_input_height": 512,
            "flow_input_width": 512,
            "flow_height": 16,
            "flow_width": 16,
            "sampling_hz": {"image": rates["image"], "flow": rates["flow"]},
            # Small acquisition jitter, like a real camera, so the pipeline
            # is sensor-paced rather than metronomic.
            "camera_config": {"sim_config": {"frame_jitter_s": 0.002}},
        }
    )
    if ground_truth_flow:
        apply_ground_truth_flow(vision_config)
    if log_full_s:
        apply_log_full_s(vision_config, float(log_full_s))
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
            name=MYACTUATOR,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=_myactuator_config(motors, rates["myactuator"]),
            port=int(os.environ.get(MYACTUATOR_PORT_ENV, "2002")),
            data_topics={"feedback": MYACTUATOR_FEEDBACK_TOPIC},
            action_topic=MYACTUATOR_ACTION_TOPIC,
        ),
    ]


def build_agents(
    cylinders: int | None = None,
    topic_hz: float | None = None,
    cylinder_ids: list[int] | None = None,
    propeller_ids: list[int] | None = None,
    motor_config: Mapping[str, Any] | None = None,
) -> list[AgentSpec]:
    """One sine agent driving every motor with per-motor parameters.

    Args:
        cylinders: Active cylinder count (see ``configs/motors.yaml``);
            None keeps the configured value.
        topic_hz: Override the pipeline rate for the agent's command loop
            (see :func:`build_components`); None keeps the config value.
        cylinder_ids: Cylinder CAN ids to drive instead of the configured
            table (see :func:`_load_motors`); None keeps the file's ids.
        propeller_ids: Propeller CAN ids to drive instead of the
            configured ones; None keeps the file's ids.
        motor_config: Resolved Hydra motor table; None loads the bench file.

    Returns:
        The agent specs, ready for :func:`run_demo`.
    """
    motors = _load_motors(
        cylinders,
        cylinder_ids=cylinder_ids,
        propeller_ids=propeller_ids,
        motor_config=motor_config,
    )
    rate_hz = component_rates(topic_hz, _RATE_COMPONENTS)["myactuator"]
    n_cyl = len(motors["cylinder_ids"])
    n_prop = len(motors["propeller_ids"])
    motor_ids = motors["cylinder_ids"] + motors["propeller_ids"]
    amp = [rpm / motors["max_rpm"] for rpm in motors["cylinder_sine_rpm"]] + [
        0.0
    ] * n_prop
    freq_hz = [*motors["cylinder_freqs_hz"], *([0.0] * n_prop)]
    propeller_rpms = motors["propeller_bias_rpms"]
    if isinstance(propeller_rpms, (int, float)):
        propeller_rpms = [propeller_rpms] * n_prop
    if len(propeller_rpms) != n_prop:
        raise ValueError(
            "propeller_bias_rpms must have one speed per propeller"
        )
    bias = [0.0] * n_cyl + [
        float(rpm) / motors["max_rpm"] for rpm in propeller_rpms
    ]
    return [
        AgentSpec(
            agent_id=AGENT_ID,
            config={
                "action_topic": MYACTUATOR_ACTION_TOPIC,
                "n_actuators": len(motor_ids),
                "motor_ids": motor_ids,
                "amp": amp,
                "freq_hz": freq_hz,
                "bias": bias,
                # The command loop rides the feedback rate, as in v0.
                "command_hz": rate_hz,
            },
            obs_spec=[],
        ),
    ]


def expected_timing(topic_hz: float | None = None) -> dict[str, float]:
    """Expected publish periods per timing series, for the timing self-test.

    One entry per publisher the demo runs: the vision node's image and
    flow streams at the pipeline rate, and the MyActuator feedback.

    Args:
        topic_hz: The pipeline rate (see :func:`build_components`); None
            keeps the configured value.

    Returns:
        Mapping of ``timing/...`` series name to its expected period (s).
    """
    period = 1.0 / component_rates(topic_hz, _RATE_COMPONENTS)["myactuator"]
    return {
        f"timing/{VISION}/dt_pub_img_s": period,
        f"timing/{VISION}/dt_pub_flow_s": period,
        f"timing/{MYACTUATOR}/dt_pub_feedback_s": period,
    }


def build_viewer_config(
    cylinders: int | None = None,
    topic_hz: float | None = None,
    cylinder_ids: list[int] | None = None,
    propeller_ids: list[int] | None = None,
    motor_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """v1 viewer config with one panel per active motor.

    The static parts (streams, ports, rates) come from
    ``configs/viewer.yaml``; the per-motor panels are generated from the
    layout in ``configs/motors.yaml`` -- commanded and feedback
    superimposed per motor, the feedback (RPM on both backends) scaled
    onto the commanded [-1, 1] axis by the shared unit convention of
    :mod:`flowgames.actuation.units`.

    Args:
        cylinders: Active cylinder count; None keeps the configured value.
        topic_hz: The rate every publisher runs at (see
            :func:`build_components`); the viewer pull rate is raised to
            ``PULL_HEADROOM`` times it. None keeps the configured pull rate.
        cylinder_ids: Cylinder CAN ids to drive instead of the configured
            table (see :func:`_load_motors`); None keeps the file's ids.
        propeller_ids: Propeller CAN ids to drive instead of the
            configured ones; None keeps the file's ids.
        motor_config: Resolved Hydra motor table; None loads the bench file.

    Returns:
        The viewer config dict, ready for :func:`run_demo`.
    """
    motors = _load_motors(
        cylinders,
        cylinder_ids=cylinder_ids,
        propeller_ids=propeller_ids,
        motor_config=motor_config,
    )
    config = dict(gg.load_configuration(str(_CFG_DIR / "viewer.yaml")))
    config["pull_hz"] = pull_hz_for(
        max(component_rates(topic_hz, _RATE_COMPONENTS).values())
    )
    labeled = [("Cylinder", i) for i in motors["cylinder_ids"]] + [
        ("Propeller", i) for i in motors["propeller_ids"]
    ]
    cmd_scale, fb_scale = overlay_scales(
        motors["max_rpm"], normalized_axis=True
    )
    config["panels"] = [
        {
            "name": f"{kind} {motor_id}",
            "unit": "norm",
            "series": [
                {
                    "label": "commanded",
                    "topic": MYACTUATOR_ACTION_TOPIC,
                    "kind": "feedback",
                    "index": position,
                    "node": "env",
                    "scale": cmd_scale,
                },
                {
                    "label": "feedback",
                    "topic": MYACTUATOR_FEEDBACK_TOPIC,
                    "kind": "feedback",
                    "index": position,
                    "node": MYACTUATOR,
                    "scale": fb_scale,
                },
            ],
        }
        for position, (kind, motor_id) in enumerate(labeled)
    ]
    return config
