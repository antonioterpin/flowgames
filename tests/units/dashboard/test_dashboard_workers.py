"""Tests for which dashboard workers start and what status they report.

Absent hardware must never look like broken hardware. ``_start_workers``
spawns nothing for an actuator with no motors and reports ``missing`` so
the UI can say why, and ``Worker.run`` classifies a *setup* failure as
``missing`` (the frontend hides it) but a failure after setup as
``error`` -- hardware that WAS there and broke must stay visible. The
per-worker loops refuse to run before setup rather than reading a
half-initialized device.
"""

import pathlib
import re
import threading
import time
from typing import Any
from unittest.mock import MagicMock

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import flowgames.actuation.actuator as actuator_module
from flowgames import settings
from flowgames.dashboard import app
from flowgames.dashboard import workers as workers_module
from flowgames.dashboard.state import DashboardState
from flowgames.dashboard.workers import (
    ActuatorWorker,
    CameraWorker,
    TorqueWorker,
    Worker,
)
from tests.support.goggles_spy import spy_goggles


class _SetupFails(Worker):
    def setup(self) -> None:
        raise RuntimeError("no such device")


class _LoopFails(Worker):
    def loop(self) -> None:
        raise RuntimeError("cable pulled")


def test_start_workers_skips_motorless_actuator_and_reports_missing(
    monkeypatch: pytest.MonkeyPatch, dashboard_state: DashboardState
) -> None:
    """No worker spawns for a motorless actuator; its status says why."""
    spawned: list[str] = []
    monkeypatch.setattr(app, "_spawn", lambda w: spawned.append(w.node_name))
    app._start_workers(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "motors": [],
                    "detect_note": "no motors answered on CAN ch 0",
                },
                {
                    "name": "maxon",
                    "enabled": True,
                    "motors": [{"id": 1, "label": "m"}],
                },
                {"name": "apisqueen", "enabled": False, "motors": []},
            ]
        },
        dashboard_state,
    )
    assert spawned == [
        "maxon"
    ], f"Only an actuator with motors may spawn a worker, got {spawned}"
    status = dashboard_state.status_snapshot()
    assert (
        status["myactuator"] == "missing: no motors answered on CAN ch 0"
    ), f"A motorless actuator must say why, got {status['myactuator']}"
    assert (
        status["apisqueen"] == "off"
    ), f"A disabled actuator stays off, got {status['apisqueen']}"


# ---- Worker.run status classification ------------------------------------


def test_setup_failure_reports_missing(
    dashboard_state: DashboardState,
) -> None:
    """A worker whose setup raises reports ``missing`` (frontend hides it)."""
    _SetupFails("maxon", dashboard_state).run()
    snapshot = dashboard_state.status_snapshot()
    assert (
        snapshot["maxon"] == "missing: no such device"
    ), f"A setup failure must report missing, got {snapshot['maxon']}"


def test_loop_failure_after_setup_reports_error(
    dashboard_state: DashboardState,
) -> None:
    """A worker that breaks after coming online stays visible as an error."""
    _LoopFails("torque_1", dashboard_state).run()
    snapshot = dashboard_state.status_snapshot()
    assert snapshot["torque_1"] == "error: cable pulled", (
        "A post-setup failure stays visible as an error, got"
        f" {snapshot['torque_1']}"
    )


def test_torque_loop_rejects_use_before_setup(
    dashboard_state: DashboardState,
) -> None:
    """Torque acquisition fails clearly when setup has not run."""
    worker = TorqueWorker("torque_1", dashboard_state, {"rate_hz": 50})

    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker.loop()


def test_actuator_loop_rejects_use_before_setup(
    dashboard_state: DashboardState,
) -> None:
    """Actuator commands fail clearly when setup has not run."""
    worker = ActuatorWorker(
        "maxon", dashboard_state, {"rate_hz": 30, "motors": [{"id": 1}]}
    )

    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker.loop()


def test_camera_loops_reject_use_before_setup(
    dashboard_state: DashboardState,
) -> None:
    """Camera acquisition and estimation require successful setup."""
    worker = CameraWorker("camera", dashboard_state, {"rate_hz": 5})

    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker._grab_loop()
    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker.loop()


def test_camera_worker_preserves_logical_pairs_at_different_rates(
    monkeypatch: pytest.MonkeyPatch, dashboard_state: DashboardState
) -> None:
    """A faster grab loop never gives the slower estimator crossed pairs."""

    class TaggedCamera:
        def __init__(self) -> None:
            self.frame = 0

        def grab_image(self) -> np.ndarray:
            pair_id, side = divmod(self.frame, 2)
            self.frame += 1
            time.sleep(0.001)
            return np.asarray([[pair_id, side]], dtype=np.float32)

    worker = CameraWorker("camera", dashboard_state, {"rate_hz": 100})
    worker._sim = False
    camera = TaggedCamera()
    monkeypatch.setattr(worker, "_camera", camera)
    observed: list[tuple[int, int, int, int]] = []

    def make_state(img1: np.ndarray) -> dict[str, Any]:
        return {"shape": img1.shape}

    def step(
        img1: np.ndarray,
        img2: np.ndarray,
        state: dict[str, Any],
    ) -> jax.Array:
        assert (
            state["shape"] == img1.shape
        ), "The estimator state must be preserved across calls."
        first = np.asarray(img1)[0, 0]
        second = np.asarray(img2)[0, 0]
        observed.append(
            (int(first[0]), int(first[1]), int(second[0]), int(second[1]))
        )
        if len(observed) == 12:
            worker.stop()
        return jnp.zeros((1, 1, 2), dtype=jnp.float32)

    monkeypatch.setattr(worker, "_make_state", make_state)
    monkeypatch.setattr(worker, "_step", step)
    monkeypatch.setattr(
        workers_module, "_compose_jpeg", lambda *args, **kwargs: b""
    )

    grab_thread = threading.Thread(target=worker._grab_loop)
    grab_thread.start()
    worker.loop()
    grab_thread.join(timeout=1.0)

    assert not grab_thread.is_alive(), "The acquisition loop must stop cleanly."
    assert len(observed) == 12, "The slower display loop must process 12 pairs."
    assert all(
        first_pair == second_pair and first_side == 0 and second_side == 1
        for first_pair, first_side, second_pair, second_side in observed
    ), f"Every estimator input must be one ordered logical pair, got {observed}"
    assert camera.frame > 2 * len(
        observed
    ), "Acquisition must outrun display so the test covers pair coalescing."


def test_wandb_attach_is_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FLOWGAMES_USE_WANDB gates the dashboard's W&B handler.

    Same flag as the viewer demos: without it the dashboard stays a live
    diagnostics page (no W&B run); with it the workers' metrics and
    hardware-failure logs stream to the configured project.
    """
    spy = spy_goggles(monkeypatch, app)

    monkeypatch.delenv("FLOWGAMES_USE_WANDB", raising=False)
    app._maybe_attach_wandb()
    assert (
        spy.wandb == []
    ), f"Without the opt-in no W&B handler may attach, got {spy.wandb}"

    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    app._maybe_attach_wandb()
    assert (
        len(spy.wandb) == 1
    ), f"The opt-in must attach exactly one handler, got {spy.wandb}"
    handler = spy.wandb[0]
    assert handler["project"] == settings.WANDB_PROJECT, (
        "The dashboard must stream to the configured project, got"
        f" {handler['project']}"
    )
    assert handler["scopes"] == [
        "flowgames"
    ], f"The handler must cover the flowgames scope, got {handler}"
    identity = handler["config"]
    assert (
        identity["experiment"] == "dashboard"
    ), f"The experiment must name the dashboard, got {identity}"
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", identity["training_run"]
    ), (
        "The training run must be the session's start date and time,"
        f" got {identity}"
    )
    assert (
        identity["backend"] == "sim"
    ), f"The backend must record sim vs hardware, got {identity}"


def test_session_storage_attaches_under_the_session_dir(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The session's local goggles storage covers the flowgames scope.

    Persistence is a handler concern: the app attaches a local storage
    handler under ``results/dashboard/<session>/``, so every session
    leaves its data copy with or without W&B.
    """
    spy = spy_goggles(monkeypatch, app)
    handlers: list[dict[str, object]] = []

    def fake_storage(*, path: object, name: str) -> dict[str, object]:
        record: dict[str, object] = {"path": path, "name": name}
        handlers.append(record)
        return record

    monkeypatch.setattr(app.gg, "LocalStorageHandler", fake_storage)
    app._attach_session_storage()

    assert spy is not None, "The goggles spy must be active."
    assert (
        len(handlers) == 1
    ), f"Exactly one storage handler must attach, got {handlers}"
    stored_path = str(handlers[0]["path"])
    assert stored_path == str(
        pathlib.Path("results/dashboard") / app.SESSION_STAMP
    ), f"The storage must sit under the session directory, got {stored_path}"
    assert handlers[0].get("scopes") == [
        "flowgames"
    ], f"The handler must cover the flowgames scope, got {handlers[0]}"


def test_actuator_resolves_its_detected_device_on_hardware(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """On hardware the detected CAN channel or port lands in the config.

    A configured default that survives a failed detection would point the
    worker at the wrong device, so detection results are resolved through
    ``pick_detected_device``: the driver's answer replaces the config
    value, and nothing detected is an error rather than a fallback.
    """
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", True)

    class _Driver:
        """Actuator class stub reporting what it found on the bus."""

        @staticmethod
        def detect_channel() -> list[str]:
            return ["1"]

        @staticmethod
        def detect_port() -> list[str]:
            return ["/dev/ttyUSB3"]

    worker = ActuatorWorker(
        "myactuator",
        dashboard_state,
        {"rate_hz": 30, "motors": [{"id": 1}], "detect_channel": True},
    )
    monkeypatch.setattr(worker, "_actuator_cls", lambda: _Driver)
    channel_config: dict[str, Any] = {"channel": 0}
    worker._resolve_device(channel_config)
    assert (
        channel_config["channel"] == 1
    ), f"The detected channel must win, got {channel_config}"

    port_worker = ActuatorWorker(
        "maxon",
        dashboard_state,
        {"rate_hz": 30, "motors": [{"id": 1}], "detect_port": True},
    )
    monkeypatch.setattr(port_worker, "_actuator_cls", lambda: _Driver)
    port_config: dict[str, Any] = {"port": "/dev/ttyUSB0"}
    port_worker._resolve_device(port_config)
    assert (
        port_config["port"] == "/dev/ttyUSB3"
    ), f"The detected port must win, got {port_config}"


def test_pacer_holds_the_configured_period_and_drops_missed_slots() -> None:
    """A loop's interval is its period, not its period plus its work.

    Sleeping a full period after the work would put the interval at the
    work plus the period -- the camera's display loop reported 343 ms on
    a 200 ms period, so the configured rate was unreachable and the
    reported interval carried the work twice. Work that overruns the
    period must not accumulate catch-up debt either.
    """
    now = 100.0
    slept: list[float] = []

    def clock() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        slept.append(seconds)
        now += seconds

    pacer = workers_module._Pacer(0.2, clock=clock, sleep=sleep)

    now += 0.14  # the estimator step, well inside the period
    pacer.wait()
    assert slept == [
        pytest.approx(0.06)
    ], f"The pacer must sleep the remainder of the period, got {slept}"
    assert now == pytest.approx(
        100.2
    ), f"One iteration must take exactly one period, got {now - 100.0}"

    now += 0.5  # work overruns the period by more than a full slot
    pacer.wait()
    assert slept == [
        pytest.approx(0.06)
    ], f"An overrun must not sleep, got {slept}"

    now += 0.01
    pacer.wait()
    assert slept[-1] == pytest.approx(0.19), (
        "After an overrun the grid re-anchors one period after the work,"
        f" got {slept}"
    )


def test_concurrent_emissions_keep_the_scope_step_ordered(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """Two threads of one worker must dispatch steps in order.

    The goggles handlers enforce a monotone step per scope and drop any
    event arriving below the highest step seen, so a worker that emits
    from two threads (the camera acquires and displays) must not
    interleave taking the step with dispatching the event -- an
    inversion silently loses the event from the session log and W&B.
    """
    dispatched: list[int] = []
    took_step = threading.Event()

    class _StaggeredLogger:
        """Dispatches slowly on the first thread, instantly on the second.

        Announces that a step was taken, then stalls, so the second
        thread reaches its own emission while the first is mid-dispatch:
        the interleaving that inverts the steps, deterministically.
        """

        def dictionary(self, **kwargs: object) -> None:
            step = kwargs["step"]
            assert isinstance(step, int), f"An integer step, got {step!r}"
            if not took_step.is_set():
                took_step.set()
                time.sleep(0.2)
            dispatched.append(step)

    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: _StaggeredLogger()
    )
    worker = Worker("camera", dashboard_state)

    def emit_after_the_first_step() -> None:
        assert took_step.wait(timeout=10.0), "The first thread must emit."
        worker._log_metrics("timing", {"camera/dt_display_s": 0.2})

    display = threading.Thread(target=emit_after_the_first_step)
    display.start()
    worker._log_metrics("timing", {"camera/dt_loop_s": 0.01})
    display.join(timeout=30.0)

    assert not display.is_alive(), "Both emissions must complete."
    assert dispatched == [0, 1], (
        "Steps must reach the handlers in order; an out-of-order step is"
        f" dropped and its event lost, got {dispatched}"
    )


def test_capture_flag_sets_both_camera_streams(
    dashboard_state: DashboardState,
) -> None:
    """``--log-full-s`` turns the capture on or off for one session.

    The flag sets ``camera.log_full_s`` for both streams and wins over
    the config; ``0`` disables a capture the config enables (the camera
    worker drops zero periods); ``None`` keeps the config value; a
    config without a camera section is left alone.
    """
    config: dict[str, object] = {"camera": {"rate_hz": 5}}
    app._apply_capture_override(config, 10.0)
    camera = config["camera"]
    assert isinstance(camera, dict), f"The camera section, got {config}"
    assert camera["log_full_s"] == {
        "image": 10.0,
        "flow": 10.0,
    }, f"The flag must set both streams, got {camera}"

    app._apply_capture_override(config, 0.0)
    worker = CameraWorker("camera", dashboard_state, dict(camera))
    assert worker._full_log_periods == {}, (
        "A zero period must disable the capture, got"
        f" {worker._full_log_periods}"
    )

    untouched: dict[str, object] = {"camera": {"rate_hz": 5}}
    app._apply_capture_override(untouched, None)
    assert untouched == {
        "camera": {"rate_hz": 5}
    }, f"Without the flag the config must win, got {untouched}"
    cameraless: dict[str, object] = {"torque": {}}
    app._apply_capture_override(cameraless, 10.0)
    assert cameraless == {
        "torque": {}
    }, f"A config without a camera section is left alone, got {cameraless}"


def test_session_artifact_uploads_the_local_log(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On shutdown the session's local log is registered as an artifact.

    A path-mapping payload is the W&B artifact contract: the session
    directory is uploaded byte-exact, so the run's data can be pulled
    back from W&B for postprocessing.
    """
    logger = MagicMock()
    monkeypatch.setattr(app.gg, "get_logger", lambda name, **kwargs: logger)
    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    monkeypatch.chdir(str(tmp_path))
    session_dir = tmp_path / "results" / "dashboard" / app.SESSION_STAMP
    session_dir.mkdir(parents=True)

    app._publish_session_artifact()

    assert (
        logger.artifact.call_count == 1
    ), f"Exactly one artifact must be emitted, got {logger.artifact}"
    payload = logger.artifact.call_args.args[0]
    assert payload["path"] == str(
        pathlib.Path("results/dashboard") / app.SESSION_STAMP
    ), f"The artifact must point at the session directory, got {payload}"
    assert (
        payload["type"] == "dashboard-session"
    ), f"The artifact type must identify a dashboard session, got {payload}"
    assert (
        app.SESSION_STAMP in payload["name"]
    ), f"The artifact name must carry the session stamp, got {payload}"


def test_session_artifact_respects_opt_in_and_missing_log(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No artifact without the W&B opt-in or without a local log."""
    logger = MagicMock()
    monkeypatch.setattr(app.gg, "get_logger", lambda name, **kwargs: logger)
    monkeypatch.chdir(str(tmp_path))
    session_dir = tmp_path / "results" / "dashboard" / app.SESSION_STAMP

    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "")
    session_dir.mkdir(parents=True)
    app._publish_session_artifact()
    assert (
        logger.artifact.call_count == 0
    ), f"Without the opt-in no artifact may be emitted, got {logger.artifact}"

    monkeypatch.setenv("FLOWGAMES_USE_WANDB", "true")
    session_dir.rmdir()
    app._publish_session_artifact()
    assert (
        logger.artifact.call_count == 0
    ), f"Without a local log no artifact may be emitted, got {logger.artifact}"


def test_each_worker_streams_on_its_own_scope(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """Two workers' metric streams must not share a goggles scope.

    The W&B integration enforces a monotonically increasing step per
    scope while every worker counts its own steps: on a shared scope the
    fastest worker's step ceiling drops every other worker's events as
    out-of-order (the step-regressed flood, W&B stuck at a few steps).
    """
    created: list[dict[str, object]] = []

    def fake_get_logger(name: str, **kwargs: object) -> MagicMock:
        created.append({"name": name, **kwargs})
        return MagicMock()

    monkeypatch.setattr(workers_module.gg, "get_logger", fake_get_logger)
    TorqueWorker("torque_1", dashboard_state, {"rate_hz": 50})
    ActuatorWorker(
        "maxon", dashboard_state, {"rate_hz": 30, "motors": [{"id": 1}]}
    )

    scopes = [entry["scope"] for entry in created]
    assert scopes == [
        "flowgames.dashboard.torque_1",
        "flowgames.dashboard.maxon",
    ], f"Each worker must get its own metrics scope, got {scopes}"
    metadata = [entry.get("config_wandb") for entry in created]
    assert all(
        m == {"node_id": "dashboard", "type": "episodes"} for m in metadata
    ), (
        "The W&B metadata must identify the dashboard node with the"
        f" episodes type, got {metadata}"
    )
    assert all(
        entry.get("with_metrics") for entry in created
    ), f"The per-worker loggers must be metrics-enabled, got {created}"


def test_torque_worker_streams_its_samples_as_metrics(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """Torque readings reach the goggles sinks, not only the web state.

    Without the metric stream, the W&B opt-in attaches a handler that
    never receives a value and the session run stays empty.
    """
    metrics = MagicMock()
    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: metrics
    )
    worker = TorqueWorker("torque_1", dashboard_state, {"rate_hz": 200})

    class _StubSensor:
        """Sensor stand-in returning a constant reading, no serial port."""

        def read_measurement(self) -> float:
            """Return a fixed torque value."""
            return 0.5

    monkeypatch.setattr(worker, "_sensor", _StubSensor())
    thread = threading.Thread(target=worker.loop)
    thread.start()
    time.sleep(0.05)
    worker.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive(), "The worker loop must stop when asked."

    torque_samples = [
        call.kwargs["data"]
        for call in metrics.dictionary.call_args_list
        if call.kwargs.get("name") == "torque_1"
        and "torque_raw" in call.kwargs["data"]
    ]
    assert torque_samples, (
        "Torque readings must stream as goggles metrics for the W&B" " opt-in."
    )
    assert torque_samples[-1]["torque_raw"] == pytest.approx(
        0.5
    ), f"The streamed value must be the reading, got {torque_samples[-1]}"
    timing = [
        call.kwargs["data"]
        for call in metrics.dictionary.call_args_list
        if call.kwargs.get("name") == "timing"
    ]
    assert timing, (
        "The loop interval must stream under timing/, like the" " components'."
    )
    assert all(
        "torque_1/dt_loop_s" in d for d in timing
    ), f"The timing series is the per-iteration interval, got {timing}"


def test_actuator_worker_pushes_native_feedback(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """The plotted feedback equals the commanded speed in native units.

    Every backend reports feedback in its native hardware unit (RPM for
    the CAN motors), so the worker overlays it with the shared feedback
    scale of ``flowgames.actuation.units`` and never re-scales by the
    motor max. Re-scaling was issue #173: an 800 RPM sim feedback was
    displayed as 640000.
    """
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    monkeypatch.setattr(actuator_module, "RUN_ON_HARDWARE", False)
    metrics = MagicMock()
    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: metrics
    )
    config_yaml = pathlib.Path(str(tmp_path)) / "simmotors.yaml"
    config_yaml.write_text(
        "actuator_model: MyActuator\n"
        "actuation_mode: speed\n"
        "channel: 0\n"
        'bitrate: "1M"\n'
        "max_actuation_speed: [150.0, 800.0]\n"
    )
    worker = ActuatorWorker(
        "myactuator",
        dashboard_state,
        {
            "config": str(config_yaml),
            "motors": [{"id": 1}, {"id": 19}],
            "rate_hz": 200.0,
        },
    )
    worker.setup()
    dashboard_state.set_command(
        "myactuator", 19, bias=800.0, amplitude=0.0, freq_hz=0.0
    )
    thread = threading.Thread(target=worker.loop)
    thread.start()
    time.sleep(0.1)
    worker.stop()
    thread.join(timeout=2.0)
    assert not thread.is_alive(), "The worker loop must stop when asked."

    history = dashboard_state.motor_hist_snapshot()["myactuator/19"]
    assert history, "The worker must have pushed motor samples."
    _, target, feedback = history[-1]
    assert target == pytest.approx(
        800.0
    ), f"The commanded speed is plotted in native units, got {target}"
    metric_calls = [
        call.kwargs
        for call in metrics.dictionary.call_args_list
        if call.kwargs.get("name") == "myactuator"
    ]
    motor_samples = [
        c["data"] for c in metric_calls if "19/measured_speed" in c["data"]
    ]
    assert motor_samples, (
        "The worker must stream its motor samples as goggles metrics"
        f" (for the W&B opt-in), got {metric_calls}"
    )
    assert motor_samples[-1]["19/measured_speed"] == pytest.approx(800.0), (
        f"The streamed measured speed must be the native value, got"
        f" {motor_samples[-1]}"
    )
    assert motor_samples[-1]["19/commanded_speed"] == pytest.approx(800.0), (
        f"The commanded speed must stream alongside the measured one,"
        f" got {motor_samples[-1]}"
    )
    assert feedback == pytest.approx(800.0), (
        "The feedback is already in native units and must not be"
        f" re-scaled by the motor max, got {feedback}"
    )


def test_camera_full_payload_schedule_arms_then_fires(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """log_full_s arms on the first check and fires once per period.

    An unconfigured stream is never due, so the option stays a no-op by
    default.
    """
    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: MagicMock()
    )
    worker = CameraWorker(
        "camera",
        dashboard_state,
        {"rate_hz": 5, "log_full_s": {"image": 2.0}},
    )

    assert not worker._full_log_due(
        "image", now=100.0
    ), "The first check only arms the deadline."
    assert not worker._full_log_due(
        "image", now=101.0
    ), "Before the period elapses the stream is not due."
    assert worker._full_log_due(
        "image", now=102.5
    ), "One period in, the stream must be due exactly once."
    assert not worker._full_log_due(
        "image", now=102.6
    ), "Right after firing, the deadline must be re-armed."
    assert not worker._full_log_due(
        "flow", now=300.0
    ), "A stream without a configured period is never due."


def test_camera_full_payloads_emit_the_raw_arrays(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """A due capture emits the raw arrays through goggles.

    The attached handlers own persistence, so the events must carry the
    unmodified arrays: the PIV pair as image events, the flow estimate
    as a vector field, each stamped with the session clock.
    """
    metrics = MagicMock()
    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: metrics
    )
    worker = CameraWorker(
        "camera",
        dashboard_state,
        {"rate_hz": 5, "log_full_s": {"image": 1.0, "flow": 1.0}},
    )
    prev = np.full((4, 4), 7, dtype=np.uint8)
    curr = np.full((4, 4), 9, dtype=np.uint8)
    flow = np.ones((2, 2, 2), dtype=np.float32)

    worker._emit_full_payloads(prev, curr, flow, now=100.0)  # arms
    worker._emit_full_payloads(prev, curr, flow, now=101.5)  # fires

    assert (
        metrics.image.call_count == 2
    ), f"Both PIV images must be emitted, got {metrics.image.call_count}"
    emitted_first = metrics.image.call_args_list[0].args[0]
    assert np.array_equal(
        emitted_first, prev
    ), "The emitted image must be the raw array."
    assert (
        emitted_first.dtype == np.uint8
    ), f"The emitted dtype must be preserved, got {emitted_first.dtype}"
    assert metrics.vector_field.call_count == 1, (
        "The flow must be emitted as a vector field, got"
        f" {metrics.vector_field.call_count}"
    )
    emitted_flow = metrics.vector_field.call_args.args[0]
    assert np.array_equal(
        emitted_flow, flow
    ), "The emitted flow must be the raw estimate."
    for call in [*metrics.image.call_args_list, metrics.vector_field.call_args]:
        assert (
            "time" in call.kwargs["custom_step"]
        ), f"Every payload carries the session clock, got {call.kwargs}"


def test_camera_worker_runs_the_sim_pipeline_end_to_end(
    tmp_path: object,
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """The sim camera pipeline produces a composite, timing, and payloads.

    Exercises the real chain -- ``CameraSim`` grab thread, flow
    estimation, the composite JPEG for the browser, the display-loop
    timing series, and the ``log_full_s`` capture events -- so the sim
    dashboard's camera panel is known to work before a hardware session.
    """
    metrics = MagicMock()
    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: metrics
    )
    monkeypatch.setattr(settings, "RUN_ON_HARDWARE", False)
    vision_cfg = str(
        pathlib.Path("tests/hw_diagnostics/configs/vision.yaml").resolve()
    )
    estimator_cfg = str(
        pathlib.Path(
            "tests/hw_diagnostics/configs/flow_estimator.yaml"
        ).resolve()
    )
    monkeypatch.chdir(str(tmp_path))
    worker = CameraWorker(
        "camera",
        dashboard_state,
        {
            "config": vision_cfg,
            "flow_estimator": estimator_cfg,
            "rate_hz": 20,
            "log_full_s": {"image": 0.15, "flow": 0.15},
            "sim_config": {
                "image_shape": [64, 64],
                "seeding_density_range": [0.02, 0.04],
            },
        },
    )
    worker.setup()
    display = threading.Thread(target=worker.loop)
    display.start()

    def captured() -> bool:
        """Whether timing and both capture kinds have all been emitted."""
        timing_seen = any(
            call.kwargs.get("name") == "timing"
            and "camera/dt_display_s" in call.kwargs["data"]
            for call in metrics.dictionary.call_args_list
        )
        return (
            timing_seen
            and metrics.image.call_count >= 2
            and metrics.vector_field.call_count >= 1
        )

    # The first display pass compiles the estimator; wait for a second
    # pass and a due capture, stopping as soon as the evidence is in.
    deadline = time.perf_counter() + 30.0
    while time.perf_counter() < deadline and not captured():
        time.sleep(0.1)
    worker.stop()
    display.join(timeout=10.0)
    worker.teardown()
    assert not display.is_alive(), "The display loop must stop when asked."

    assert (
        dashboard_state.get_camera()
    ), "The composite JPEG must reach the browser state."
    timing_keys = {
        key
        for call in metrics.dictionary.call_args_list
        if call.kwargs.get("name") == "timing"
        for key in call.kwargs["data"]
    }
    assert (
        "camera/flow_compute_s" in timing_keys
    ), f"The estimator step must be timed, got {timing_keys}"
    assert (
        "camera/dt_display_s" in timing_keys
    ), f"The display loop interval must be timed, got {timing_keys}"
    assert (
        metrics.image.call_count >= 2
    ), f"The PIV pair must be captured, got {metrics.image.call_count}"
    assert metrics.vector_field.call_count >= 1, (
        "The flow must be captured, got" f" {metrics.vector_field.call_count}"
    )
