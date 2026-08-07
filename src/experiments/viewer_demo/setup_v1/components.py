"""Setup-v1 component specs for the viewer demo (sim and hardware).

v1 = MyActuator CAN motors on one channel -- spinning cylinders (sinusoid,
zero bias) and propellers (constant bias, zero amplitude) -- plus the PIV
camera and laser. The motor layout (ids, per-cylinder frequencies, RPM
values, active cylinder count) lives in ``configs/motors.yaml``; one sine
agent drives every motor with per-motor parameters normalized by the
actuator's ``max_actuation_speed``. The single pipeline rate lives in
``configs/rates.yaml`` (``--topic-hz`` overrides it for either backend).
The same list runs in sim or on hardware --
``FLOWGAMES_SIM`` selects each node's backend; only the camera backend and
the laser differ.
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
    pull_hz_for,
)
from flowgames.actuation.units import overlay_scales

_CFG_DIR = Path(__file__).resolve().parent / "configs"

# --- Topics published on the bus (tapped by the viewer) ----------------------
MYACTUATOR_FEEDBACK_TOPIC = "/myactuator/feedback"
MYACTUATOR_ACTION_TOPIC = "/myactuator/action"

# --- Node names / agent id ---------------------------------------------------
VISION = "vision"
MYACTUATOR = "myactuator"
AGENT_ID = "sine"


def _load_rates(topic_hz: float | None) -> dict[str, float]:
    """Component rates from ``configs/rates.yaml``.

    One key per stream, as in setup_v0. The shipped values are equal, so
    the pipeline stays single-rate by default, but a stream can be moved
    on its own without a code change -- publishing flow slower than the
    pairs it is estimated from, say.

    Args:
        topic_hz: Override every configured rate with this value, or None
            to keep the file's values.

    Returns:
        Mapping of rate name to Hz.
    """
    rates = {
        key: float(value)
        for key, value in gg.load_configuration(
            str(_CFG_DIR / "rates.yaml")
        ).items()
    }
    if topic_hz is not None:
        return {key: float(topic_hz) for key in rates}
    return rates


def _load_motors(cylinders: int | None) -> dict[str, Any]:
    """Motor layout from ``configs/motors.yaml``.

    Args:
        cylinders: Override the configured active cylinder count, or None
            to keep the file's value.

    Returns:
        The layout with the cylinder tables sliced to the active count.

    Raises:
        ValueError: If the active count is outside the installed table.
    """
    layout = dict(gg.load_configuration(str(_CFG_DIR / "motors.yaml")))
    ids = [int(i) for i in layout["cylinder_ids"]]
    freqs = [float(f) for f in layout["cylinder_freqs_hz"]]
    count = int(cylinders if cylinders is not None else layout["cylinders"])
    if not 1 <= count <= len(ids):
        raise ValueError(f"cylinders must be within 1..{len(ids)}, got {count}")
    return {
        "cylinder_ids": ids[:count],
        "cylinder_freqs_hz": freqs[:count],
        "propeller_ids": [int(i) for i in layout["propeller_ids"]],
        "max_rpm": float(layout["max_rpm"]),
        "cylinder_sine_rpm": float(layout["cylinder_sine_rpm"]),
        "propeller_bias_rpm": float(layout["propeller_bias_rpm"]),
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
) -> list[ComponentSpec]:
    """v1 components: camera + laser, and the MyActuator node.

    Args:
        cylinders: Active cylinder count (see ``configs/motors.yaml``);
            None keeps the configured value.
        topic_hz: Override the pipeline rate in ``configs/rates.yaml``
            with this value (a backend-independent override, e.g. 100 Hz). The
            flow rate then shows what the configured estimator sustains
            at that demand.
        ground_truth_flow: Publish the sim camera's known flow instead of
            estimating it (zero latency), so a rate-stress run measures the
            pipeline rather than estimation compute. Sim only.
        log_full_s: Optional period (seconds) for the camera node's
            full-payload capture of the PIV pair and the flow estimate;
            ``None``/``0`` disables it (see ``build_vision_config``).

    Returns:
        The component specs, ready for :func:`run_demo`.
    """
    motors = _load_motors(cylinders)
    rates = _load_rates(topic_hz)
    return [
        ComponentSpec(
            name=VISION,
            type="vision",
            launch_fn_name="launch_camera",
            # Sim camera self-paces pair generation at the pipeline rate (small
            # jitter) like a real camera, so the pipeline is sensor-paced.
            config=build_vision_config(
                image_hz=rates["image_hz"],
                flow_hz=rates["flow_hz"],
                sim_frame_rate=rates["camera_pair_hz"],
                sim_frame_jitter_s=0.002,
                ground_truth_flow=ground_truth_flow,
                log_full_s=log_full_s,
            ),
            port=2003,
            data_topics={"images": IMAGES_TOPIC, "flow": FLOW_TOPIC},
        ),
        ComponentSpec(
            name=MYACTUATOR,
            type="actuator",
            launch_fn_name="launch_actuator",
            config=_myactuator_config(motors, rates["myactuator_feedback_hz"]),
            port=2002,
            data_topics={"feedback": MYACTUATOR_FEEDBACK_TOPIC},
            action_topic=MYACTUATOR_ACTION_TOPIC,
        ),
    ]


def build_agents(
    cylinders: int | None = None,
    topic_hz: float | None = None,
) -> list[AgentSpec]:
    """One sine agent driving every motor with per-motor parameters.

    Args:
        cylinders: Active cylinder count (see ``configs/motors.yaml``);
            None keeps the configured value.
        topic_hz: Override the pipeline rate for the agent's command loop
            (see :func:`build_components`); None keeps the config value.

    Returns:
        The agent specs, ready for :func:`run_demo`.
    """
    motors = _load_motors(cylinders)
    rate_hz = _load_rates(topic_hz)["myactuator_feedback_hz"]
    n_cyl = len(motors["cylinder_ids"])
    n_prop = len(motors["propeller_ids"])
    motor_ids = motors["cylinder_ids"] + motors["propeller_ids"]
    amp = [motors["cylinder_sine_rpm"] / motors["max_rpm"]] * n_cyl + [
        0.0
    ] * n_prop
    freq_hz = [*motors["cylinder_freqs_hz"], *([0.0] * n_prop)]
    bias = [0.0] * n_cyl + [
        motors["propeller_bias_rpm"] / motors["max_rpm"]
    ] * n_prop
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
    period = 1.0 / _load_rates(topic_hz)["myactuator_feedback_hz"]
    return {
        f"timing/{VISION}/dt_pub_img_s": period,
        f"timing/{VISION}/dt_pub_flow_s": period,
        f"timing/{MYACTUATOR}/dt_pub_feedback_s": period,
    }


def build_viewer_config(
    cylinders: int | None = None,
    topic_hz: float | None = None,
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
            ``PULL_HEADROOM`` times it. None keeps the shipped pull rate.

    Returns:
        The viewer config dict, ready for :func:`run_demo`.
    """
    motors = _load_motors(cylinders)
    config = dict(gg.load_configuration(str(_CFG_DIR / "viewer.yaml")))
    config["pull_hz"] = pull_hz_for(max(_load_rates(topic_hz).values()))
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
