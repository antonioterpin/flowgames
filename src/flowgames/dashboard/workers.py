"""Background workers that drive the hardware and feed the dashboard state.

Each worker owns one node (torque sensor, actuator, or camera), runs in its own
thread, and is robust to hardware errors: a failed init or loop iteration is
reported via ``state.set_status`` and never takes the web server down. Each
motor tracks ``clip(bias + amplitude*sin(wt), -cap, cap)`` in the actuator's
native command units (RPM for the CAN/EPOS motors, throttle for an ESC), then
normalized by the actuator's max for apply().
"""

# Hardware drivers (canlib, pypylon, serial) and jax are imported lazily inside
# each worker so the dashboard never loads a driver for a disabled node, or one
# whose library is absent; the checkout-only config layering (see the package
# docstring) is imported lazily for the same reason -- which deliberately
# trips PLC0415 (import-not-top).
# ruff: noqa: PLC0415

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.actuation.units import overlay_scales
from flowgames.utils import advance_periodic_deadline, pick_detected_device

from .state import DashboardState

# The app attaches the shared console handler (attach_console) at
# startup, so everything logged here reaches the terminal as well as the
# goggles sinks (socket / W&B / log files) -- hardware failures must land
# in all of them.
logger = gg.get_logger("flowgames.dashboard", scope="flowgames.dashboard")

# One stamp per dashboard process, taken at import: it names the W&B
# training run and the camera worker's full-payload store directory, so
# a session's on-disk data and its run correlate.
SESSION_STAMP = time.strftime("%Y-%m-%d_%H-%M-%S")


def _metrics_logger_for(node_name: str) -> gg.GogglesLogger:
    """One metrics logger per node, each on its own scope.

    The W&B integration enforces a monotonically increasing step per
    scope, and every worker counts its own steps -- on a shared scope
    the fastest worker's step ceiling would drop every other worker's
    events as out-of-order. The per-node scopes sit under ``flowgames``,
    so the app's opt-in handler receives them all. The W&B metadata
    identifies the whole page as one node (``node_id: dashboard``) with
    the ``episodes`` metric type, matching the component-logger
    convention of :mod:`flowgames.logging`.

    Args:
        node_name: The worker's node name.

    Returns:
        A metrics-enabled logger scoped to the node.
    """
    return gg.get_logger(
        f"flowgames.dashboard.{node_name}",
        scope=f"flowgames.dashboard.{node_name}",
        with_metrics=True,
        config_wandb={"node_id": "dashboard", "type": "episodes"},
    )


# Valid GSV-3 stream rates (Hz). We stream no faster than we display, so the
# serial buffer never backs up (a backlog grows the display lag, then overflows
# and desyncs the byte stream -- the "fine then weird after a while" symptom).
_GSV_DATARATES = (1, 10, 50, 100, 500, 1000)

# Acquisition rate the simulated camera is paced at (Hz).
_SIM_GRAB_HZ = 60.0


def load_node_config(path: str) -> gg.PrettyConfig:
    """Load a dashboard sub-config with the machine-local overlay applied.

    The overlay section in ``local.yaml`` is keyed by the config file's stem
    (``.../maxon.yaml`` -> section ``maxon``), so the dashboard workers see
    the same layered config as the standalone diagnostics.

    Args:
        path: Path to the sub-config YAML (as given in ``dashboard.yaml``).

    Returns:
        The layered configuration.
    """
    from tests.hw_diagnostics._harness import load_local_config

    return load_local_config(Path(path).stem, path=path)


def _nearest_datarate(hz: float) -> int:
    """Closest valid GSV stream rate to the requested read rate."""
    return min(_GSV_DATARATES, key=lambda r: abs(r - hz))


class _Pacer:
    """Absolute-grid pacing for one loop of one worker.

    Sleeping a full period after each iteration would make the interval
    the work plus the period, so a loop would report an interval above
    its configured one and never reach the configured rate: at the
    camera's display rate the estimator step alone doubled it. Sleeping
    the remainder to the next grid point keeps the loop on its
    configured period and makes an interval above it mean the work no
    longer fits. Missed slots are dropped instead of bursting.
    """

    def __init__(
        self,
        period: float,
        *,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Anchor the grid one period ahead of now.

        Args:
            period: Loop period in seconds.
            clock: Monotonic clock, in seconds.
            sleep: Blocking sleep, in seconds.
        """
        self._period = period
        self._clock = clock
        self._sleep = sleep
        self._deadline = clock() + period

    def wait(self) -> None:
        """Sleep until this loop's next slot, then advance the grid."""
        remaining = self._deadline - self._clock()
        if remaining > 0.0:
            self._sleep(remaining)
        self._deadline = advance_periodic_deadline(
            deadline=self._deadline,
            period=self._period,
            completed_at=self._clock(),
        )


class Worker(threading.Thread):
    """Base worker: a daemon thread with cooperative stop + status reporting."""

    def __init__(self, name: str, state: DashboardState) -> None:
        """Initialize the worker thread.

        Args:
            name: Node name (used as the status/feedback key).
            state: Shared dashboard state.
        """
        super().__init__(daemon=True, name=name)
        self.node_name = name
        self.state = state
        self._stop_event = threading.Event()
        self._rate_ema = 0.0
        self._last_tick: float | None = None
        self._last_rate_report = 0.0
        self._metric_step = 0
        # Every emission on this worker's scope holds this lock across
        # BOTH taking the step and dispatching the event: the handlers
        # enforce a monotone step per scope and drop anything that
        # arrives below the highest step seen. A worker with more than
        # one emitting thread (the camera acquires and displays) would
        # otherwise interleave the two operations and lose events.
        self._emit_lock = threading.Lock()
        self._metrics = _metrics_logger_for(name)

    def stop(self) -> None:
        """Request the worker to stop after the current iteration."""
        self._stop_event.set()

    def _log_metrics(self, name: str, data: Mapping[str, Any]) -> None:
        """Stream one metrics sample through goggles.

        The web UI reads ``DashboardState`` directly; these dictionaries
        feed the goggles sinks, so a session run with the W&B opt-in
        (``FLOWGAMES_USE_WANDB``, see the app) leaves the same signals
        inspectable after the fact. Series names follow the component
        convention: values under the node name (``torque_1/torque_raw``,
        ``myactuator/19/measured_speed``) and loop intervals in seconds
        under ``timing/`` -- the same shapes the experiment nodes log.

        Args:
            name: Series group, the node name or ``"timing"``.
            data: Metric values keyed by topic, one sample per call.
        """
        with self._emit_lock:
            self._metrics.dictionary(
                name=name,
                data=dict(data),
                step=self._next_step(),
                custom_step={"time": self.state.now()},
            )

    def _next_step(self) -> int:
        """Return the next step of this worker's metric scope.

        One counter per worker: every event kind on the scope (metric
        dictionaries, images, vector fields) shares it, keeping the
        scope's step sequence monotone. Call with ``_emit_lock`` held and
        dispatch the event before releasing it.

        Returns:
            The step index to stamp on the next event.
        """
        step = self._metric_step
        self._metric_step += 1
        return step

    def _tick(self) -> None:
        """Measure the actual loop frequency (EMA) and report it ~2x/s."""
        # perf_counter(), not monotonic(): both are monotonic, but monotonic()
        # is ~15 ms coarse on Windows, which quantizes this Hz readout. The
        # dt > 0 guard stays as a cheap backstop.
        now = time.perf_counter()
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                inst = 1.0 / dt
                self._rate_ema = (
                    inst
                    if self._rate_ema == 0.0
                    else 0.85 * self._rate_ema + 0.15 * inst
                )
                self._log_metrics("timing", {f"{self.node_name}/dt_loop_s": dt})
        self._last_tick = now
        if now - self._last_rate_report >= 0.5:
            self.state.set_rate(self.node_name, self._rate_ema)
            self._last_rate_report = now

    def run(self) -> None:
        """Set up, loop until stopped, then tear down -- all error-guarded.

        A setup failure means the hardware is not there (unplugged, powered
        off, or unreachable): the node reports ``missing`` and the frontend
        hides its panel. A failure after setup means hardware that WAS there
        broke mid-run: the node reports ``error`` and stays visible so the
        operator sees what died.
        """
        logger.info(f"{self.node_name}: starting...")
        try:
            self.setup()
            self.state.set_status(self.node_name, "ok")
            logger.info(f"{self.node_name}: online")
        except Exception as exc:  # hardware/init failure: report, don't crash
            self.state.set_status(self.node_name, f"missing: {exc}")
            logger.warning(
                f"{self.node_name}: NOT DETECTED ({exc!r}) -- hidden in "
                "the UI"
            )
            return
        try:
            self.loop()
        except Exception as exc:
            self.state.set_status(self.node_name, f"error: {exc}")
            logger.error(f"{self.node_name}: LOOP FAILED: {exc!r}")
        finally:
            try:
                self.teardown()
            except Exception as exc:
                # A failed teardown can leave the hardware live (a spinning
                # motor, a lit laser); the operator must see it.
                logger.error(
                    f"{self.node_name}: teardown failed ({exc!r}) -- the "
                    "node may not have reached its safe-off state."
                )

    def setup(self) -> None:
        """Acquire hardware. Override in subclasses."""

    def loop(self) -> None:
        """Run until ``self._stop_event`` is set. Override in subclasses."""

    def teardown(self) -> None:
        """Release hardware. Override in subclasses."""


class TorqueWorker(Worker):
    """Read a torque sensor at a fixed rate into the sliding-window state."""

    def __init__(
        self,
        name: str,
        state: DashboardState,
        cfg: dict[str, Any],
        index: int = 0,
    ) -> None:
        """Store config for a single torque sensor (``index`` = its slot)."""
        super().__init__(name, state)
        self._cfg = cfg
        self._index = index
        self._sensor = None
        self._period = 1.0 / float(cfg.get("rate_hz", 50))

    def setup(self) -> None:
        """Load config, resolve the port, build the sensor, start the stream."""
        from flowgames.settings import RUN_ON_HARDWARE
        from flowgames.torque.factory import get_torque_sensor
        from flowgames.torque.hw.gsv3 import TorqueSensorGSV
        from flowgames.torque.torque_sensor import TorqueSensorConfig
        from tests.hw_diagnostics._harness import local_values_error

        config = load_node_config(self._cfg["config"])
        if self._cfg.get("port"):
            config["port"] = self._cfg["port"]
        elif self._cfg.get("serial") and RUN_ON_HARDWARE:
            # Pin this sensor to a specific amplifier by USB serial number.
            # Unlike a /dev/ttyUSB* index it is stable across replug, so with
            # multiple sensors which-is-which stays deterministic.
            config["port"] = TorqueSensorGSV.data_port_for_serial(
                self._cfg["serial"]
            )
        elif self._cfg.get("detect_port") and RUN_ON_HARDWARE:
            # detect_port returns one port per physical amplifier; pick the
            # one for this sensor's slot so multiple sensors don't collide.
            config["port"] = pick_detected_device(
                TorqueSensorGSV.detect_port(),
                device="GSV torque amplifier",
                index=self._index,
            )
        elif RUN_ON_HARDWARE and "port" not in config:
            # Nothing resolves this amplifier: no per-sensor port/serial/
            # detect_port in dashboard.yaml and no fallback port in the
            # sensor config.
            raise local_values_error(
                [f"dashboard.torque.sensors[{self._index}].serial"]
            )
        self._sensor = get_torque_sensor(TorqueSensorConfig.from_config(config))
        # Configure like the torque diagnostic (set rate, tare, start), but
        # stream at our display rate -- not the config's 1000 Hz -- so the
        # serial buffer never backs up. Skipping set_datarate also leaves the
        # GSV in a format read_measurement can't parse (-> None forever).
        self._sensor.set_datarate(_nearest_datarate(1.0 / self._period))
        self._sensor.set_zero()
        self._sensor.start()

    def loop(self) -> None:
        """Read into the sliding window; survive glitches without freezing.

        A torque read can fail transiently (a USB hiccup, or a serial overflow
        that desyncs the byte stream). We never let that kill the thread --
        which would freeze the plot for good: on error we flag a warning,
        flush to realign, and carry on. A sustained run of unreadable frames
        also triggers a flush so the stream re-syncs.
        """
        sensor = self._sensor
        if sensor is None:
            raise RuntimeError(
                "TorqueWorker.loop() requires successful setup()."
            )
        conn = getattr(sensor, "serial_connection", None)
        misses = 0
        ok = True
        pacer = _Pacer(self._period)
        while not self._stop_event.is_set():
            self._tick()
            try:
                value = sensor.read_measurement()
                # Drain backlog to the latest sample so the plot stays
                # real-time; bounded so a flooding sensor can't trap us.
                if conn is not None:
                    guard = 0
                    while conn.in_waiting >= 3 and guard < 4000:
                        latest = sensor.read_measurement()
                        if latest is not None:
                            value = latest
                        guard += 1
            except Exception as exc:  # transient serial error: recover, not die
                value = None
                ok = False
                self.state.set_status(self.node_name, f"warn: {exc}")
                if conn is not None:
                    try:
                        conn.reset_input_buffer()
                    except Exception as flush_exc:
                        logger.error(
                            f"{self.node_name}: failed to flush the serial "
                            f"input buffer after a read error "
                            f"({flush_exc!r})."
                        )
            if value is None:
                misses += 1
                if conn is not None and misses >= 50:  # ~1s desync -> realign
                    conn.reset_input_buffer()
                    misses = 0
            else:
                misses = 0
                if not ok:
                    self.state.set_status(self.node_name, "ok")
                    ok = True
                self.state.push_torque(self.node_name, float(value))
                self._log_metrics(self.node_name, {"torque_raw": float(value)})
            pacer.wait()

    def teardown(self) -> None:
        """Stop the stream and close the serial connection."""
        if self._sensor is not None:
            try:
                self._sensor.stop()
            finally:
                close = getattr(self._sensor, "close", None)
                if close is not None:
                    close()


def actuator_cls(name: str) -> type:
    """Return the concrete hardware actuator class for a dashboard node name."""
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


class ActuatorWorker(Worker):
    """Drive each motor of one actuator with its own live sinusoid command."""

    def __init__(
        self, name: str, state: DashboardState, cfg: dict[str, Any]
    ) -> None:
        """Store config for one actuator and its motors."""
        super().__init__(name, state)
        self._cfg = cfg
        self._actuator = None
        self._motor_ids = [int(m["id"]) for m in cfg["motors"]]
        self._period = 1.0 / float(cfg.get("rate_hz", 30))
        # _norm_max: the actuator's native max -- the value apply() normalizes
        # against (RPM for the CAN/EPOS motors, the throttle ceiling for an
        # ESC). _max_speed: that native max capped by max_command (the safety
        # ceiling + UI/clamp scale). These differ when max_command is set, and
        # MUST NOT be conflated: normalize by _norm_max, clamp by _max_speed.
        self._norm_max: dict[int, float] = {}
        self._max_speed: dict[int, float] = {}
        # Per-motor (command, feedback) series scales, resolved in setup()
        # from the shared unit convention (flowgames.actuation.units).
        self._scales: dict[int, tuple[float, float]] = {}
        # Some actuators report feedback in a different unit than they command
        # (the apisqueen ESC takes a throttle fraction but reports RPM), so an
        # overlay is meaningless -- feedback: false plots the command only.
        self._read_feedback = bool(cfg.get("feedback", True))
        from flowgames.settings import RUN_ON_HARDWARE

        self._sim = not RUN_ON_HARDWARE

    def setup(self) -> None:
        """Load config, detect the port/channel, build the actuator."""
        from flowgames.actuation import (
            get_actuator,
            get_actuator_config_from_dict,
        )
        from tests.hw_diagnostics._harness import local_values_error

        config = load_node_config(self._cfg["config"])
        if (
            not self._sim
            and config.get("actuator_model") == "Maxon"
            and "epos_library_path" not in config
        ):
            # ActuatorConfigMaxon has a default library path, but silently
            # falling back to it would hide an unconfigured install; hardware
            # runs require the explicit local.yaml value.
            raise local_values_error(
                [f"{Path(self._cfg['config']).stem}.epos_library_path"]
            )
        # Address motors the way this actuator expects: a positional ESC (the
        # apisqueen) counts actuators; the CAN/EPOS motors are keyed by id.
        # Injecting motor_ids into a positional config is rejected with a
        # warning, so set n_actuators there instead.
        if "n_actuators" in config:
            config["n_actuators"] = len(self._motor_ids)
        else:
            config["motor_ids"] = self._motor_ids
        self._resolve_device(config)
        self._actuator = get_actuator(get_actuator_config_from_dict(config))
        self._norm_max = self._resolve_norm_max()
        # Per-motor (command, feedback) series scales from the shared
        # convention (flowgames.actuation.units): the command is
        # normalized against the native max for apply(), the feedback
        # arrives in native units on every backend. The viewers take
        # their scales from the same function.
        self._scales = {
            mid: overlay_scales(cap) for mid, cap in self._norm_max.items()
        }
        cap = self._cfg.get("max_command")
        self._max_speed = {
            mid: (v if cap is None else min(v, float(cap)))
            for mid, v in self._norm_max.items()
        }
        for mid in self._motor_ids:
            self.state.set_motor_max(
                self.node_name, mid, self._max_speed.get(mid, 1.0)
            )

    def _resolve_norm_max(self) -> dict[int, float]:
        """Per-motor native max -- the value ``apply()`` normalizes against.

        This is the actuator's ``max_actuation_speed`` (RPM for the CAN/EPOS
        motors; the throttle ceiling for an ESC). Commands are normalized by
        this; the separate ``max_command`` cap only limits the clamp + UI.
        """
        cfg = getattr(self._actuator, "config", None)
        ms = getattr(cfg, "max_actuation_speed", None)
        ids = getattr(cfg, "motor_ids", None) or self._motor_ids
        if ms is None:
            return dict.fromkeys(self._motor_ids, 1.0)
        if isinstance(ms, (list, tuple)):
            mapping = dict(zip(ids, ms))
            return {m: float(mapping.get(m, 1.0)) for m in self._motor_ids}
        return dict.fromkeys(self._motor_ids, float(ms))

    def _resolve_device(self, config: dict[str, Any]) -> None:
        """Auto-detect the serial port or CAN channel into ``config``."""
        if self._sim:
            return  # sim: the factory builds the sim actuator, no device
        cls = self._actuator_cls()
        device = f"{self.node_name} controller"
        if self._cfg.get("detect_channel"):
            config["channel"] = int(
                pick_detected_device(cls.detect_channel(), device=device)
            )
        elif self._cfg.get("detect_port"):
            config["port"] = pick_detected_device(
                cls.detect_port(), device=device
            )

    def _actuator_cls(self):
        """Return the concrete actuator class for this worker's name."""
        return actuator_cls(self.node_name)

    def loop(self) -> None:
        """Apply each motor's sinusoid and publish feedback every tick."""
        actuator = self._actuator
        if actuator is None:
            raise RuntimeError(
                "ActuatorWorker.loop() requires successful setup()."
            )
        t0 = time.perf_counter()
        pacer = _Pacer(self._period)
        while not self._stop_event.is_set():
            self._tick()
            t = time.perf_counter() - t0
            command: dict[int, float] = {}
            targets: dict[int, float] = {}
            for mid in self._motor_ids:
                c = self.state.get_command(self.node_name, mid)
                speed = c.bias + c.amplitude * math.sin(
                    2.0 * math.pi * c.freq_hz * t
                )
                # Clamp to the safety/UI cap, then normalize by the actuator's
                # NATIVE max for apply() -- not the cap. (Dividing by the cap
                # would re-inflate the command: a "0.25 cap" on a max=1 ESC
                # would send full throttle.)
                cap = self._max_speed.get(mid, 1.0)
                speed = max(-cap, min(cap, speed))
                targets[mid] = speed
                cmd_scale, _ = self._scales.get(mid, (1.0, 1.0))
                command[mid] = speed / cmd_scale
            actuator.apply(command)
            samples: dict[str, float] = {}
            feedback = actuator.get_feedback() if self._read_feedback else []
            for i, mid in enumerate(self._motor_ids):
                # None (not NaN) for missing/disabled feedback: NaN serializes
                # to an invalid-JSON token that breaks the browser's parser.
                fb = float(feedback[i]) if i < len(feedback) else None
                if fb is not None:
                    # Feedback arrives in native units on every backend, so
                    # it goes on the native-unit plot with the shared
                    # feedback scale (1.0) -- no hardware/sim branch.
                    _, fb_scale = self._scales.get(mid, (1.0, 1.0))
                    fb *= fb_scale
                self.state.push_motor(self.node_name, mid, targets[mid], fb)
                samples[f"{mid}/commanded_speed"] = targets[mid]
                if fb is not None:
                    samples[f"{mid}/measured_speed"] = fb
            self._log_metrics(self.node_name, samples)
            pacer.wait()

    def teardown(self) -> None:
        """Zero + release the actuator."""
        if self._actuator is not None:
            try:
                self._actuator.stop()
            finally:
                close = getattr(self._actuator, "close", None)
                if close is not None:
                    close()


class CameraWorker(Worker):
    """Grab PIV pairs, estimate flow, and publish a composite JPEG."""

    def __init__(
        self, name: str, state: DashboardState, cfg: dict[str, Any]
    ) -> None:
        """Store the camera/flow config."""
        super().__init__(name, state)
        self._cfg = cfg
        self._camera = None
        self._step = None
        self._make_state = None
        self._period = 1.0 / float(cfg.get("rate_hz", 5))
        # Per-panel display height of the composite JPEG (configurable so the
        # render and browser payload can be downsized).
        self._display_height = int(cfg.get("display_height", 360))
        # Optional periodic full-payload capture of the PIV pair and
        # the flow estimate, per stream in seconds -- the ``log_full_s``
        # convention of the environment's camera node. Due captures are
        # emitted through goggles (the pair as image events, the flow as
        # a vector field); the attached handlers persist them -- the
        # session's local log stores the raw data, W&B shows renderings.
        self._full_log_periods: dict[str, float] = {
            stream: float(period)
            for stream, period in (cfg.get("log_full_s") or {}).items()
            if period
        }
        self._next_full_log: dict[str, float] = {}
        # Acquisition and display are decoupled: a grab thread drains the
        # camera as fast as it delivers (so its buffer never overflows and
        # drops frames), publishing the latest consecutive pair here; the
        # worker's own loop estimates flow on that pair at the display rate.
        self._frame_lock = threading.Lock()
        self._latest_image_pair = None
        self._grab_thread: threading.Thread | None = None
        self._cam_ok = True
        from flowgames.settings import RUN_ON_HARDWARE

        # On hardware grab_image() blocks until the next frame, pacing the grab
        # loop at the camera rate; the sim camera returns instantly, so pace it
        # to a realistic rate instead of busy-spinning a core.
        self._sim = not RUN_ON_HARDWARE

    def setup(self) -> None:
        """Build the camera + flow estimator; the laser fires only on hw."""
        from flowgames.logging import create_component_loggers, set_loggers
        from flowgames.settings import RUN_ON_HARDWARE
        from flowgames.vision.camera import (
            CameraConfig,
            TriggeredCameraConfig,
            get_camera_config_from_dict,
        )
        from tests.hw_diagnostics._harness import local_values_error
        from tests.support.flow_estimator import (
            build_flow_estimator,
            flow_shape_from_config,
        )

        general, episodic = create_component_loggers(
            name="dashboard_vision", first_episode_number=0
        )
        set_loggers(general, episodic)

        config = load_node_config(self._cfg["config"])
        cam_cfg = dict(config["camera_config"])

        if RUN_ON_HARDWARE:
            from flowgames.vision.hw import OptolutionCamera

            # The camera owns its laser: start() resolves the port (when
            # detect_laser_port is set), opens it, and enables illumination.
            cam_cfg["detect_laser_port"] = bool(self._cfg.get("detect_port"))
            stem = Path(self._cfg["config"]).stem
            required = []
            if "homography" not in cam_cfg:
                required.append(f"{stem}.camera_config.homography")
            if not cam_cfg["detect_laser_port"] and "laser_port" not in cam_cfg:
                required.append(f"{stem}.camera_config.laser_port")
            if required:
                raise local_values_error(required)
            camera_config = get_camera_config_from_dict(cam_cfg)
            assert isinstance(
                camera_config, TriggeredCameraConfig
            ), "OptolutionCamera requires a TriggeredCameraConfig."
            self._camera = OptolutionCamera(config=camera_config)
            self._camera.start()
            image_shape = (
                int(cam_cfg["image_height"]),
                int(cam_cfg["image_width"]),
            )
        else:
            # sim: a simulated camera fed a synthetic vortex; no laser.
            from flowgames.vision.sim.synthpix import CameraSim
            from tests.sim_diagnostics.vision_flow import make_known_flow

            sim_cfg = self._cfg.get("sim_config") or {
                "image_shape": [256, 256],
                "seeding_density_range": [0.02, 0.04],
            }
            h, w = (int(v) for v in sim_cfg.get("image_shape", [256, 256]))
            cam_cfg.update(
                sim_config=sim_cfg,
                image_width=w,
                image_height=h,
                triggered_mode=False,
            )
            self._camera = CameraSim(CameraConfig.from_config(cam_cfg))
            self._camera.set_flow_field(make_known_flow((h, w), "vortex", 4.0))
            image_shape = (h, w)

        est_cfg = load_node_config(self._cfg["flow_estimator"])
        flow_shape = flow_shape_from_config(image_shape, est_cfg)
        self._step, self._make_state = build_flow_estimator(
            image_shape, flow_shape, est_cfg
        )

        # Start draining the camera immediately; the worker's loop() consumes.
        self._grab_thread = threading.Thread(
            target=self._grab_loop,
            name=f"{self.node_name}-grab",
            daemon=True,
        )
        self._grab_thread.start()

    def _full_log_due(self, stream: str, now: float) -> bool:
        """Report whether a stream's full-payload period has elapsed.

        The first check only arms the deadline, so a session captures
        its first full payload one period in -- the same schedule the
        environment's camera node uses for ``log_full_s``.

        Args:
            stream: Config key of the stream (``image`` or ``flow``).
            now: Current ``time.perf_counter()`` reading.

        Returns:
            Whether the stream is due (and its deadline was advanced).
        """
        interval = self._full_log_periods.get(stream)
        if interval is None:
            return False
        deadline = self._next_full_log.get(stream)
        if deadline is None:
            self._next_full_log[stream] = now + interval
            return False
        if now < deadline:
            return False
        self._next_full_log[stream] = advance_periodic_deadline(
            deadline=deadline,
            period=interval,
            completed_at=time.perf_counter(),
        )
        return True

    def _emit_full_payloads(
        self, prev: Any, curr: Any, flow: Any, now: float
    ) -> None:
        """Emit the due full payloads through goggles.

        The PIV pair goes out as image events and the flow estimate as a
        vector field, stamped with the session clock; the attached
        goggles handlers own persistence.

        Args:
            prev: First image of the latest PIV pair.
            curr: Second image of the latest PIV pair.
            flow: Latest flow estimate, shape ``(H, W, 2)``.
            now: Current ``time.perf_counter()`` reading.
        """
        import numpy as np

        session_time = self.state.now()
        if self._full_log_due("image", now):
            image1, image2 = np.asarray(prev), np.asarray(curr)
            with self._emit_lock:
                self._metrics.image(
                    image1,
                    step=self._next_step(),
                    name="camera/image1",
                    custom_step={"time": session_time},
                )
                self._metrics.image(
                    image2,
                    step=self._next_step(),
                    name="camera/image2",
                    custom_step={"time": session_time},
                )
        if self._full_log_due("flow", now):
            flow_np = np.asarray(flow)
            with self._emit_lock:
                self._metrics.vector_field(
                    flow_np,
                    step=self._next_step(),
                    name="camera/flow",
                    custom_step={"time": session_time},
                )

    def _set_cam_status(self, msg: str, ok: bool) -> None:
        """Report camera status only on a healthy<->unhealthy transition."""
        if ok != self._cam_ok:
            self._cam_ok = ok
            self.state.set_status(self.node_name, msg)

    def _grab_loop(self) -> None:
        """Drain the camera into the latest consecutive frame pair.

        Runs as fast as the camera delivers so its buffer never overflows
        (an overflow is what drops frames). The badge shows this acquisition
        rate; the display loop samples the pair at its own, slower pace.
        """
        camera = self._camera
        if camera is None:
            raise RuntimeError(
                "CameraWorker._grab_loop() requires successful setup()."
            )
        # The sim grab returns as soon as a pair exists, so pace it to a
        # realistic acquisition rate; on hardware the camera itself paces.
        pacer = _Pacer(1.0 / _SIM_GRAB_HZ) if self._sim else None
        while not self._stop_event.is_set():
            self._tick()  # camera badge reports the acquisition rate
            if pacer is not None:
                pacer.wait()
            try:
                image1 = camera.grab_image()
                image2 = camera.grab_image()
            except Exception as exc:  # transient grab error: warn, keep going
                self._set_cam_status(f"warn: grab failed ({exc})", ok=False)
                time.sleep(0.005)
                continue
            if image1 is None or image2 is None:
                # None == acquisition couldn't keep up -> a dropped frame.
                self._set_cam_status(
                    "warn: dropping frames (cable/code too slow)", ok=False
                )
                time.sleep(0.005)
                continue
            self._set_cam_status("ok", ok=True)
            with self._frame_lock:
                self._latest_image_pair = (image1, image2)

    def loop(self) -> None:
        """Estimate flow on the latest frame pair and publish a JPEG.

        Decoupled from acquisition (see _grab_loop): runs at the display rate
        on whatever the freshest consecutive pair is, so a slow estimate never
        stalls the camera or drops frames.
        """
        import jax.numpy as jnp
        import numpy as np

        step = self._step
        make_state = self._make_state
        if step is None or make_state is None:
            raise RuntimeError(
                "CameraWorker.loop() requires successful setup()."
            )
        est_state = None
        last_display: float | None = None
        pacer = _Pacer(self._period)
        while not self._stop_event.is_set():
            with self._frame_lock:
                image_pair = self._latest_image_pair
            if image_pair is None:
                pacer.wait()
                continue
            image1, image2 = image_pair
            i1 = jnp.asarray(np.asarray(image1), dtype=jnp.float32)[None]
            i2 = jnp.asarray(np.asarray(image2), dtype=jnp.float32)[None]
            if est_state is None:
                est_state = make_state(i1)
            compute_started = time.perf_counter()
            flow = np.asarray(step(i1, i2, est_state))
            now = time.perf_counter()
            # The grab loop's _tick covers acquisition; the display loop
            # times its own interval and the estimator step, mirroring
            # the env camera node's flow_compute_time_s.
            timing = {f"{self.node_name}/flow_compute_s": now - compute_started}
            if last_display is not None:
                timing[f"{self.node_name}/dt_display_s"] = now - last_display
            last_display = now
            self._log_metrics("timing", timing)
            self._emit_full_payloads(image1, image2, flow, now)
            self.state.set_camera(
                _compose_jpeg(
                    np.asarray(image2), flow, target_h=self._display_height
                )
            )
            pacer.wait()

    def teardown(self) -> None:
        """Stop the grab thread, disable the laser, release the camera."""
        if self._grab_thread is not None:
            self._grab_thread.join(timeout=3.0)
        if self._camera is not None:
            try:
                # Closes the camera and its laser.
                self._camera.close()
            except Exception as exc:
                logger.error(
                    f"{self.node_name}: camera close failed ({exc!r}) -- "
                    "the laser may still be lit."
                )


def _compose_jpeg(image: Any, flow: Any, target_h: int = 360) -> bytes:
    """Build a [grayscale | flow magnitude | vorticity] side-by-side JPEG.

    ``target_h`` sets the per-panel display height (smaller = lighter render +
    less data to the browser).
    """
    import cv2
    import numpy as np

    def _fit(bgr: Any) -> Any:
        scale = target_h / bgr.shape[0]
        return cv2.resize(bgr, (int(bgr.shape[1] * scale), target_h))

    gray = np.clip(image, 0, 255).astype(np.uint8)
    gray = _fit(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))

    # flow magnitude -> sequential JET (0 = blue, fast = red).
    mag = np.linalg.norm(flow, axis=-1)
    mag_n = np.clip(mag / (float(mag.max()) or 1.0), 0, 1)
    mag_u8 = (mag_n * 255).astype(np.uint8)
    heat = _fit(cv2.applyColorMap(mag_u8, cv2.COLORMAP_JET))

    # vorticity (dv/dx - du/dy) -> symmetric map (zero = mid, CW/CCW = ends).
    u, v = flow[..., 0], flow[..., 1]
    vort = np.gradient(v, axis=1) - np.gradient(u, axis=0)
    vort_n = np.clip(vort / (float(np.abs(vort).max()) or 1.0), -1, 1)
    vort_u8 = (vort_n * 127.5 + 127.5).astype(np.uint8)
    swirl = _fit(cv2.applyColorMap(vort_u8, cv2.COLORMAP_JET))

    composite = cv2.hconcat([gray, heat, swirl])
    ok, buf = cv2.imencode(".jpg", composite, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return buf.tobytes() if ok else b""
