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


def test_camera_full_payload_logging_is_periodic(
    monkeypatch: pytest.MonkeyPatch,
    dashboard_state: DashboardState,
) -> None:
    """log_full_s arms on the first check and logs once per period.

    The dashboard reuses the environment camera node's ``log_full_s``
    convention so a manual session's PIV pair and flow estimate are
    stored for later analysis (through the W&B opt-in). Without the
    option nothing is logged.
    """
    metrics = MagicMock()
    monkeypatch.setattr(
        workers_module, "_metrics_logger_for", lambda name: metrics
    )
    worker = CameraWorker(
        "camera",
        dashboard_state,
        {"rate_hz": 5, "log_full_s": {"image": 2.0}},
    )

    worker._log_full_if_due("image", [("image1", 1)], now=100.0)
    assert (
        metrics.dictionary.call_count == 0
    ), "The first check only arms the deadline; nothing logs yet."
    worker._log_full_if_due("image", [("image1", 1)], now=101.0)
    assert (
        metrics.dictionary.call_count == 0
    ), "Before the period elapses nothing may log."
    worker._log_full_if_due("image", [("image1", 7)], now=102.5)
    assert (
        metrics.dictionary.call_count == 1
    ), "One period in, the full payload must log exactly once."
    logged = metrics.dictionary.call_args.kwargs
    assert (
        logged["name"] == "camera"
    ), f"Full payloads log under the node name, got {logged}"
    assert logged["data"] == {
        "image1": 7
    }, f"The due payloads must be logged as given, got {logged}"
    worker._log_full_if_due("flow", [("flow", 3)], now=200.0)
    worker._log_full_if_due("flow", [("flow", 3)], now=300.0)
    assert (
        metrics.dictionary.call_count == 1
    ), "A stream without a configured period must never log."
