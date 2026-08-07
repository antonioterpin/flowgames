"""Wire the dashboard onto the FlowGamesEnvironment.

The dashboard is not its own hardware stack: it detects what is connected,
describes it as the same :class:`~flowgames.environment.assemble.ComponentSpec`
values the demos use, and instantiates a ``FlowGamesEnvironment`` over them --
one torque node per detected sensor, one actuator node per detected actuator,
the camera node -- each in its own process with the production launcher. In
sim every enabled node is present. Motor commands come from
:mod:`flowgames.dashboard.agent` processes on the env's action RPC plane, and
all metrics/logging (timing series, W&B, the local session log) follow the
environment's conventions, so a dashboard session has the same properties as
a demo run.

Detection decides the component list *before* the env is wired: an absent
node is simply left out (and shown in the UI's not-detected strip), while a
node that passes detection but fails at startup is a real fault -- the env
fails fast and the page reports it.
"""

# Hardware drivers (canlib, the EPOS bindings), the config-layering harness,
# and the env + launcher stack are imported lazily inside the functions that
# need them, so the web app imports light and never loads a driver for an
# absent node -- which deliberately trips PLC0415 (import-not-top).
# ruff: noqa: PLC0415

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.environment.assemble import (
    PULL_HEADROOM,
    AgentSpec,
    ComponentSpec,
)
from flowgames.settings import DEFAULT_SIM_HZ
from flowgames.utils import pick_detected_device

# The dashboard's port block, distinct from the demos' (2000-2005, 2222) so a
# bench can keep a demo and the dashboard from colliding on a stale process.
ENV_NAME = "env"
ENV_PORT = 2400
AGENT_RPC_PORT = 2422
_COMPONENT_PORT_BASE = 2401
_COMMAND_PORT_BASE = 2431

# The camera node's UI name and bus topics.
CAMERA = "camera"
IMAGES_TOPIC = f"/{CAMERA}/images"
FLOW_TOPIC = f"/{CAMERA}/flow"

# Agent id under which the web app itself polls observations (async,
# non-acting -- the same role the browser viewer plays in the demos). It is
# configured on the env but runs in the app's process: no spawned process.
OBSERVER_AGENT_ID = "dashboard"

# Valid GSV-3 stream rates (Hz); the sensor's measure_hz must be one of them.
_GSV_DATARATES = (1, 10, 50, 100, 500, 1000)


def _effective_rate(configured_hz: float, *, hardware: bool) -> float:
    """Use one 100 Hz demand for every sim loop; preserve hardware rates."""
    if hardware:
        return float(configured_hz)
    return float(os.environ.get("FLOWGAMES_SIM_HZ", DEFAULT_SIM_HZ))


logger = gg.get_logger("flowgames.dashboard", scope="flowgames.dashboard")


def torque_topic(name: str) -> str:
    """Bus topic a torque node publishes its value on."""
    return f"/{name}/value"


def feedback_topic(name: str) -> str:
    """Bus topic an actuator node publishes its feedback on."""
    return f"/{name}/feedback"


def action_topic(name: str) -> str:
    """Bus topic the env publishes an actuator's agent action on."""
    return f"/{name}/action"


def agent_id_for(name: str) -> str:
    """Process/agent id of the actuator's dashboard-driven agent."""
    return f"{name}_agent"


def load_node_config(path: str) -> gg.PrettyConfig:
    """Load a dashboard sub-config with the machine-local overlay applied.

    The overlay section in ``local.yaml`` is keyed by the config file's stem
    (``.../maxon.yaml`` -> section ``maxon``), so the dashboard nodes see
    the same layered config as the standalone diagnostics.

    Args:
        path: Path to the sub-config YAML (as given in ``dashboard.yaml``).

    Returns:
        The layered configuration.
    """
    # Checkout-only config layering; imported lazily -- see the package
    # docstring. Deliberately trips PLC0415.
    from tests.hw_diagnostics._harness import load_local_config

    return load_local_config(Path(path).stem, path=path)


def actuator_cls(name: str) -> type:
    """Return the concrete hardware actuator class for a dashboard node name."""
    # Hardware drivers (canlib, EPOS bindings) load lazily so the dashboard
    # never imports one for a node that is absent.
    from flowgames.actuation.hw import (
        ActuatorApisqueen,
        ActuatorMaxon,
        ActuatorMyActuator,
    )

    return {
        "maxon": ActuatorMaxon,
        "apisqueen": ActuatorApisqueen,
        "myactuator": ActuatorMyActuator,
    }[name]


# ---- detection --------------------------------------------------------------


def _default_motor_label(a: dict[str, Any], motor_id: int) -> str:
    """Label for a detected-but-unconfigured motor: its group's, or generic."""
    for g in a.get("groups", []):
        if int(g["min"]) <= motor_id <= int(g["max"]):
            return f"{g.get('motor_label', 'motor')} {motor_id}"
    return f"motor {motor_id}"


def _autodetect_motors(config: dict[str, Any]) -> None:
    """Rebuild each ``detect_motors`` actuator's motor list from a bus scan.

    The scan decides the motor set: configured entries label the ids that
    replied, ids without an entry are appended with their id group's label
    (``motor <id>`` when no group matches), and configured ids that did not
    reply are hidden (logged) so the dashboard runs with the motors that are
    actually there. Two probe passes guard against a transient miss dropping
    a live motor. When nothing is detected -- an empty scan (bus dead,
    channel busy, driver missing) or a scan failure -- the motor list is
    emptied so the whole actuator is left out like any other absent node;
    the reason lands in the log and in the UI's not-detected strip.
    """
    for a in config.get("actuators", []):
        if not (a.get("enabled") and a.get("detect_motors")):
            continue
        try:
            cls = actuator_cls(a["name"])
            scan = getattr(cls, "scan_bus", None)
            if scan is None:
                logger.warning(
                    f"{a['name']}: detect_motors is set but this actuator "
                    "has no bus scan; keeping the configured motors."
                )
                continue
            # The MyActuator driver needs the Kvaser bindings, which
            # only the hardware branch may require.
            from flowgames.actuation.hw.myactuator import (
                CanBitrate,
            )

            acfg = load_node_config(a["config"])
            channel = int(acfg.get("channel", 0))
            if a.get("detect_channel"):
                channels = cls.detect_channel()
                if channels:
                    channel = int(channels[0])
            bitrate = CanBitrate(
                str(acfg.get("bitrate", CanBitrate.RATE_1M.value))
            )
            logger.info(
                f"{a['name']}: scanning CAN bus on channel "
                f"{channel} ({bitrate.value})..."
            )
            found = set(scan(channel=channel, bitrate=bitrate))
            found |= set(scan(channel=channel, bitrate=bitrate))
            configured = a.get("motors", [])
            if not found:
                a["motors"] = []
                a["detect_note"] = f"no motors answered on CAN ch {channel}"
                logger.warning(
                    f"{a['name']}: no motors answered on channel {channel} -- "
                    "the CAN bus looks dead (check motor power, cabling, the "
                    "120 ohm termination, the bitrate, and that the channel "
                    "is not claimed by another driver or process). Leaving "
                    "the actuator out."
                )
                continue
            kept = [m for m in configured if int(m["id"]) in found]
            hidden = sorted(
                int(m["id"]) for m in configured if int(m["id"]) not in found
            )
            extra = sorted(found - {int(m["id"]) for m in kept})
            a["motors"] = kept + [
                {"id": mid, "label": _default_motor_label(a, mid)}
                for mid in extra
            ]
            a["hidden_ids"] = hidden
            if hidden:
                logger.warning(
                    f"{a['name']}: configured motors {hidden} did not reply "
                    "on the bus; hiding them."
                )
            logger.info(
                f"{a['name']}: bus scan on channel {channel} found motors "
                f"{sorted(found)}; added {extra if extra else 'none'}."
            )
        except Exception as exc:
            a["motors"] = []
            a["detect_note"] = f"motor scan failed ({exc})"
            logger.warning(
                f"{a['name']}: motor auto-detection failed; leaving the "
                f"actuator out. ({exc})"
            )


def _detect_actuator_devices(config: dict[str, Any]) -> None:
    """Drop ``detect_port`` actuators whose device does not enumerate.

    Applies to the port-addressed actuators (Maxon, apisqueen); the
    CAN-addressed MyActuator is decided by its bus scan instead. An
    actuator without ``detect_port`` keeps its pinned config and is
    resolved by its node at launch.
    """
    for a in config.get("actuators", []):
        if not (a.get("enabled") and a.get("motors")):
            continue
        if a.get("detect_motors") or not a.get("detect_port"):
            continue
        try:
            found = actuator_cls(a["name"]).detect_port()
            if not found:
                a["motors"] = []
                a["detect_note"] = "no device detected"
                logger.warning(
                    f"{a['name']}: no device detected; leaving the actuator "
                    "out."
                )
        except Exception as exc:
            a["motors"] = []
            a["detect_note"] = f"device detection failed ({exc})"
            logger.warning(
                f"{a['name']}: device detection failed; leaving the "
                f"actuator out. ({exc})"
            )


def _resolve_torque_ports(config: dict[str, Any]) -> None:
    """Resolve each torque sensor's amplifier port, or mark it absent.

    Resolution order per sensor: an explicit ``port``, the USB ``serial``
    (stable across replug), ``detect_port`` by slot order, then the node
    config's fallback ``port``. A sensor that resolves to nothing gets a
    ``detect_note`` and is left out of the env.
    """
    from flowgames.torque.hw.gsv3 import TorqueSensorGSV
    from tests.hw_diagnostics._harness import (
        local_values_error,
    )

    torque = config.get("torque", {})
    if not torque.get("enabled"):
        return
    for i, s in enumerate(torque.get("sensors", [])):
        try:
            if s.get("port"):
                s["resolved_port"] = s["port"]
            elif s.get("serial"):
                s["resolved_port"] = TorqueSensorGSV.data_port_for_serial(
                    s["serial"]
                )
            elif s.get("detect_port"):
                s["resolved_port"] = pick_detected_device(
                    TorqueSensorGSV.detect_port(),
                    device="GSV torque amplifier",
                    index=i,
                )
            elif "port" in load_node_config(s["config"]):
                s["resolved_port"] = load_node_config(s["config"])["port"]
            else:
                raise local_values_error(
                    [f"dashboard.torque.sensors[{i}].serial"]
                )
        except Exception as exc:
            s["detect_note"] = str(exc)
            logger.warning(
                f"{s['name']}: torque amplifier not resolved; leaving the "
                f"sensor out. ({exc})"
            )


def detect_nodes(config: dict[str, Any]) -> None:
    """On hardware, decide what is connected before the env is wired.

    Mutates ``config`` in place: undetected nodes lose their motors (or gain
    a ``detect_note``) so the spec builder leaves them out and the UI lists
    them as not detected. In sim nothing is probed -- every enabled node has
    a sim backend, so the env gets everything.

    Must run in the main thread before the layout is built and the env
    starts, so the UI and the env agree on the motor set and the scans' bus
    traffic never interleaves with a node's.
    """
    # settings reads the environment at import; deferring keeps the web
    # server importable before the hardware flag is set.
    from flowgames.settings import RUN_ON_HARDWARE

    if not RUN_ON_HARDWARE:
        return
    _resolve_torque_ports(config)
    _autodetect_motors(config)
    _detect_actuator_devices(config)


# ---- specs ------------------------------------------------------------------


class DashboardPlan:
    """Everything the app needs to run the env and translate for the UI.

    Attributes:
        components: Component specs for the environment.
        agents: Agent specs (one dashboard-driven agent per actuator).
        obs_topics: The dashboard observer agent's observation spec.
        topic_nodes: Rate-badge mapping: observed topic -> UI node name.
        norm_max: Per actuator, per motor: the native max the normalized
            command scales by (RPM for the speed motors, throttle for an
            ESC).
        cap_native: Per actuator, per motor: the command ceiling in native
            units (the native max, lowered by ``max_command`` when set).
        command_ports: Per actuator: its agent's command RPC port.
        actuator_motors: Per actuator: its motor ids, in action order.
        actuator_feedback: Per actuator: whether it publishes feedback.
        missing: UI node name -> reason, for nodes detection left out.
        poll_hz: The observer's pull rate (headroom over the fastest node).
    """

    def __init__(self) -> None:
        self.components: list[ComponentSpec] = []
        self.agents: list[AgentSpec] = []
        self.obs_topics: list[str] = []
        self.topic_nodes: dict[str, str] = {}
        self.norm_max: dict[str, dict[int, float]] = {}
        self.cap_native: dict[str, dict[int, float]] = {}
        self.command_ports: dict[str, int] = {}
        self.actuator_motors: dict[str, list[int]] = {}
        self.actuator_feedback: dict[str, bool] = {}
        self.missing: dict[str, str] = {}
        self.poll_hz: float = 10.0
        self.torque_rate_hz: float = 0.0
        self.actuator_rate_hz: float = 0.0


def _resolve_norm_max(
    node_config: dict[str, Any], motor_ids: list[int]
) -> dict[int, float]:
    """Per-motor native max -- the value the actuator normalizes against."""
    ms = node_config.get("max_actuation_speed")
    if ms is None:
        return dict.fromkeys(motor_ids, 1.0)
    if isinstance(ms, (list, tuple)):
        ids = node_config.get("motor_ids") or motor_ids
        mapping = dict(zip([int(i) for i in ids], ms))
        return {m: float(mapping.get(m, 1.0)) for m in motor_ids}
    return dict.fromkeys(motor_ids, float(ms))


def _torque_node_config(
    sensor: dict[str, Any], rate_hz: float, *, hardware: bool
) -> dict[str, Any]:
    """The torque launcher config for one dashboard sensor."""
    config = dict(load_node_config(sensor["config"]))
    config["publish_torque"] = True
    # Log so the value and timing/<name>/dt_pub_torque_s reach goggles.
    config["log_torque"] = True
    config["sampling_hz"] = rate_hz
    config.pop("detect_port", None)  # resolved per slot by detect_nodes
    if hardware:
        config["port"] = sensor["resolved_port"]
        measure_hz = float(config.get("measure_hz", 1000))
        if int(measure_hz) not in _GSV_DATARATES:
            config["measure_hz"] = min(
                _GSV_DATARATES, key=lambda r: abs(r - measure_hz)
            )
    else:
        # Sim: pace the read loop gently and emit a visible sine.
        config["measure_hz"] = max(2.0 * rate_hz, 50.0)
        config.setdefault(
            "sim_config", {"sin_freq_hz": 0.25, "sin_amplitude": 0.05}
        )
    return config


def _actuator_node_config(
    a: dict[str, Any],
    motor_ids: list[int],
    *,
    hardware: bool,
    rate_hz: float,
) -> dict[str, Any]:
    """The actuator launcher config for one dashboard actuator."""
    from tests.hw_diagnostics._harness import (
        local_values_error,
    )

    config = dict(load_node_config(a["config"]))
    if (
        hardware
        and config.get("actuator_model") == "Maxon"
        and "epos_library_path" not in config
    ):
        # ActuatorConfigMaxon has a default library path, but silently
        # falling back to it would hide an unconfigured install; hardware
        # runs require the explicit local.yaml value.
        raise local_values_error(
            [f"{Path(a['config']).stem}.epos_library_path"]
        )
    # Address motors the way this actuator expects: a positional ESC (the
    # apisqueen) counts actuators; the CAN/EPOS motors are keyed by id.
    if "n_actuators" in config:
        config["n_actuators"] = len(motor_ids)
    else:
        config["motor_ids"] = motor_ids
    config["publish_feedback"] = bool(a.get("feedback", True))
    # Log so timing/<name>/dt_pub_feedback_s reaches goggles + W&B.
    config["log_feedback"] = True
    config["sampling_hz"] = rate_hz
    if hardware:
        # The node resolves the device at launch (physical-first channel,
        # USB-identity port), same as the demos.
        config["detect_port"] = bool(a.get("detect_port"))
        config["detect_channel"] = bool(a.get("detect_channel"))
    return config


def _flow_shape(
    est_cfg: dict[str, Any], image_shape: tuple[int, int]
) -> tuple[int, int]:
    """The estimator's output grid: resize steps override the image shape."""
    height, width = image_shape
    cfg = est_cfg.get("config", {})
    for step in cfg.get("preprocess", []):
        if step.get("name") == "resize_image":
            height, width = step["target_height"], step["target_width"]
            break
    for step in cfg.get("postprocess", []):
        if step.get("name") == "resize_flow":
            height, width = step["target_height"], step["target_width"]
            break
    return int(height), int(width)


def _camera_node_config(
    camera: dict[str, Any], *, hardware: bool, rate_hz: float
) -> dict[str, Any]:
    """The camera launcher config for the dashboard's vision node."""
    from tests.hw_diagnostics._harness import (
        local_values_error,
    )

    vision_cfg = dict(load_node_config(camera["config"]))
    est_cfg = dict(load_node_config(camera["flow_estimator"]))
    cam_cfg = dict(vision_cfg.get("camera_config", {}))

    if hardware:
        cam_cfg["detect_laser_port"] = bool(camera.get("detect_port"))
        stem = Path(camera["config"]).stem
        required = []
        if "homography" not in cam_cfg:
            required.append(f"{stem}.camera_config.homography")
        if not cam_cfg["detect_laser_port"] and "laser_port" not in cam_cfg:
            required.append(f"{stem}.camera_config.laser_port")
        if required:
            raise local_values_error(required)
        image_shape = (
            int(cam_cfg["image_height"]),
            int(cam_cfg["image_width"]),
        )
    else:
        # Sim: a synthetic PIV camera seeded with a known vortex flow, pair
        # generation self-paced at the display rate (sensor-paced pipeline).
        sim_config: dict[str, Any] = dict(
            camera.get("sim_config")
            or {"image_shape": [256, 256], "seeding_density_range": [0.02, 0.04]}
        )
        h, w = (int(v) for v in sim_config.get("image_shape", [256, 256]))
        sim_config.setdefault("initial_flow", {"kind": "vortex", "shift": 4.0})
        sim_config.setdefault("pregenerate_pairs", 64)
        sim_config.setdefault("frame_rate", rate_hz)
        cam_cfg = {
            "camera_model": "optolution",
            "image_width": w,
            "image_height": h,
            "triggered_mode": False,
            "sim_config": sim_config,
        }
        image_shape = (h, w)

    flow_h, flow_w = _flow_shape(est_cfg, image_shape)
    config: dict[str, Any] = {
        "sampling_hz": {"image": rate_hz, "flow": rate_hz},
        "publish": {"image": True, "flow": True, "seeding_density": False},
        "log": {"image": False, "flow": False, "seeding_density": False},
        "image_topic": IMAGES_TOPIC,
        "flow_topic": FLOW_TOPIC,
        "image_width": image_shape[1],
        "image_height": image_shape[0],
        "flow_width": flow_w,
        "flow_height": flow_h,
        "ff_estimator_config": est_cfg,
        "camera_config": cam_cfg,
        # A diagnostics page must not grab the GPU.
        "gpu": 0,
        "preallocate": False,
    }
    if "warmup_iters" in vision_cfg:
        config["warmup_iters"] = vision_cfg["warmup_iters"]
    log_full_s = camera.get("log_full_s")
    if log_full_s:
        config["log_full_s"] = dict(log_full_s)
    return config


def build_plan(config: dict[str, Any]) -> DashboardPlan:
    """Turn the (detection-adjusted) dashboard config into env specs.

    A node whose config cannot be built (an unset machine-local value, a
    malformed sub-config) is left out with the reason in ``plan.missing`` --
    the dashboard serves what it can rather than refusing to start.

    Args:
        config: The dashboard config, after :func:`detect_nodes`.

    Returns:
        The plan the app runs the env and the UI translation from.
    """
    from flowgames.settings import RUN_ON_HARDWARE

    plan = DashboardPlan()
    next_port = _COMPONENT_PORT_BASE
    next_command_port = _COMMAND_PORT_BASE
    rates: list[float] = []

    torque = config.get("torque", {})
    if torque.get("enabled"):
        rate_hz = _effective_rate(
            float(torque.get("rate_hz", 50)), hardware=RUN_ON_HARDWARE
        )
        plan.torque_rate_hz = rate_hz
        for sensor in torque.get("sensors", []):
            name = sensor["name"]
            if sensor.get("detect_note"):
                plan.missing[name] = sensor["detect_note"]
                continue
            try:
                node_config = _torque_node_config(
                    sensor, rate_hz, hardware=RUN_ON_HARDWARE
                )
            except Exception as exc:
                plan.missing[name] = str(exc)
                continue
            topic = torque_topic(name)
            plan.components.append(
                ComponentSpec(
                    name=name,
                    type="torque",
                    launch_fn_name="launch_torque_sensor",
                    config=node_config,
                    port=next_port,
                    data_topics={"value": topic},
                    observe_topics=[topic],
                )
            )
            next_port += 1
            plan.topic_nodes[topic] = name
            rates.append(rate_hz)

    for a in config.get("actuators", []):
        name = a["name"]
        if not a.get("enabled"):
            continue
        if not a.get("motors"):
            plan.missing[name] = a.get("detect_note", "no motors configured")
            continue
        motor_ids = [int(m["id"]) for m in a["motors"]]
        try:
            rate_hz = _effective_rate(
                float(a.get("rate_hz", 30)), hardware=RUN_ON_HARDWARE
            )
            node_config = _actuator_node_config(
                a,
                motor_ids,
                hardware=RUN_ON_HARDWARE,
                rate_hz=rate_hz,
            )
        except Exception as exc:
            plan.missing[name] = str(exc)
            continue
        has_feedback = bool(a.get("feedback", True))
        plan.actuator_rate_hz = max(plan.actuator_rate_hz, rate_hz)
        data_topics = (
            {"feedback": feedback_topic(name)} if has_feedback else {}
        )
        plan.components.append(
            ComponentSpec(
                name=name,
                type="actuator",
                launch_fn_name="launch_actuator",
                config=node_config,
                port=next_port,
                data_topics=data_topics,
                action_topic=action_topic(name),
                observe_topics=list(data_topics.values()),
            )
        )
        next_port += 1
        plan.actuator_motors[name] = motor_ids
        plan.actuator_feedback[name] = has_feedback
        norm_max = _resolve_norm_max(node_config, motor_ids)
        cap = a.get("max_command")
        plan.norm_max[name] = norm_max
        plan.cap_native[name] = {
            mid: (v if cap is None else min(v, float(cap)))
            for mid, v in norm_max.items()
        }
        plan.command_ports[name] = next_command_port
        plan.agents.append(
            AgentSpec(
                agent_id=agent_id_for(name),
                config={
                    "action_topic": action_topic(name),
                    "motor_ids": motor_ids,
                    "rate_hz": rate_hz,
                    "command_port": next_command_port,
                    # Normalized clamp per motor: the safety/UI ceiling over
                    # the native max the actuator normalizes against.
                    "caps": {
                        str(mid): plan.cap_native[name][mid] / norm_max[mid]
                        for mid in motor_ids
                    },
                },
                is_async=True,
                launch_fn_name="launch_dashboard_agent",
            )
        )
        next_command_port += 1
        # The badge reports the feedback arrival rate; a feedback-less
        # actuator (the apisqueen ESC) shows its commanded rate instead.
        badge_topic = (
            feedback_topic(name) if has_feedback else action_topic(name)
        )
        plan.topic_nodes[badge_topic] = name
        rates.append(rate_hz)

    camera = config.get("camera", {})
    if camera.get("enabled"):
        try:
            camera_rate_hz = _effective_rate(
                float(camera.get("rate_hz", 5)), hardware=RUN_ON_HARDWARE
            )
            node_config = _camera_node_config(
                camera,
                hardware=RUN_ON_HARDWARE,
                rate_hz=camera_rate_hz,
            )
        except Exception as exc:
            plan.missing[CAMERA] = str(exc)
        else:
            plan.components.append(
                ComponentSpec(
                    name=CAMERA,
                    type="vision",
                    launch_fn_name="launch_camera",
                    config=node_config,
                    port=next_port,
                    data_topics={"images": IMAGES_TOPIC, "flow": FLOW_TOPIC},
                    observe_topics=[IMAGES_TOPIC, FLOW_TOPIC],
                )
            )
            next_port += 1
            plan.topic_nodes[IMAGES_TOPIC] = CAMERA
            rates.append(camera_rate_hz)

    plan.obs_topics = sorted(
        {
            *(t for c in plan.components for t in c.observe_topics),
            *(
                c.action_topic
                for c in plan.components
                if c.action_topic is not None
            ),
        }
    )
    plan.poll_hz = PULL_HEADROOM * max(rates or [10.0])
    return plan


def build_environment(
    plan: DashboardPlan,
    *,
    use_wandb: bool,
    session_stamp: str,
    extra_ports: dict[int, str] | None = None,
) -> Any:
    """Preflight the ports and instantiate the dashboard's environment.

    The env owns everything from here: process spawn and the ready barrier,
    the reset/lifecycle protocol, the timing metrics, and -- when
    ``use_wandb`` -- the single W&B run of the session (experiment
    ``dashboard``, training run = the session stamp, ``backend`` recording
    hardware vs sim). One endless episode: no resets, no step budget.

    Args:
        plan: The wiring plan from :func:`build_plan`.
        use_wandb: Attach the env's W&B handler (the ``FLOWGAMES_USE_WANDB``
            opt-in).
        session_stamp: The session identity (names the W&B training run and
            the on-disk session directory).
        extra_ports: Extra ports to include in the preflight (the web
            server's), labeled for the failure message.

    Returns:
        The constructed :class:`~flowgames.environment.env.FlowGamesEnvironment`.

    Raises:
        SystemExit: If a required port is already in use (preflight).
    """
    # The env + launcher stack is heavy (portal, tinyros, jax-adjacent
    # imports); loading it here keeps the web app importable on its own.
    from tinyros import TinyNetworkConfig

    from flowgames.actuation.actuator_launcher import (
        launch_actuator,
    )
    from flowgames.agents.types import AgentConfig
    from flowgames.dashboard.agent import (
        launch_dashboard_agent,
    )
    from flowgames.environment.assemble import (
        build_agents_config,
        build_env_config,
        build_network,
        build_process_configs,
        collect_ports,
        preflight_ports,
        zero_reward,
    )
    from flowgames.environment.env import FlowGamesEnvironment
    from flowgames.settings import RUN_ON_HARDWARE
    from flowgames.torque.torque_sensor_launcher import (
        launch_torque_sensor,
    )
    from flowgames.vision.camera_launcher import launch_camera

    network = build_network(plan.components, ENV_NAME, ENV_PORT)
    agents_config = build_agents_config(
        plan.agents, rpc_port=AGENT_RPC_PORT, server_name="flowgames_dashboard"
    )
    # The web app itself is the observer agent: configured on the env (so
    # get_obs serves it) but never spawned as a process.
    agents = dict(agents_config.agents)
    agents[OBSERVER_AGENT_ID] = AgentConfig(
        obs_spec=list(plan.obs_topics),
        reward_fn="zero_reward",
        async_obs=True,
        async_actions=True,
    )
    agents_config = agents_config.update(agents=agents)

    env_config = build_env_config(
        plan.components,
        ENV_NAME,
        experiment="dashboard",
        training_run_name=session_stamp,
        use_wandb=use_wandb,
        wandb_extras={
            "backend": "hardware" if RUN_ON_HARDWARE else "sim",
        },
    )
    process_configs = build_process_configs(
        plan.components,
        plan.agents,
        default_agent_launch_fn="launch_dashboard_agent",
    )

    ports = collect_ports(
        network,
        agents_config,
        {
            **{
                port: f"{name} agent commands"
                for name, port in plan.command_ports.items()
            },
            **(extra_ports or {}),
        },
    )
    preflight_ports(ports)

    return FlowGamesEnvironment(
        config=env_config,
        agents_config=agents_config,
        network_config=TinyNetworkConfig.load_from_config(config=network),
        process_configs=process_configs,
        launcher_fns={
            "launch_camera": launch_camera,
            "launch_actuator": launch_actuator,
            "launch_torque_sensor": launch_torque_sensor,
            "launch_dashboard_agent": launch_dashboard_agent,
        },
        reward_fns={"zero_reward": zero_reward},
    )
