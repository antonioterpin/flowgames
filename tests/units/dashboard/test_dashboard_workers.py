"""Tests for which dashboard workers start and what status they report.

Absent hardware must never look like broken hardware. ``_start_workers``
spawns nothing for an actuator with no motors and reports ``missing`` so
the UI can say why, and ``Worker.run`` classifies a *setup* failure as
``missing`` (the frontend hides it) but a failure after setup as
``error`` -- hardware that WAS there and broke must stay visible. The
per-worker loops refuse to run before setup rather than reading a
half-initialized device.
"""

import pytest

from flowgames.dashboard import app
from flowgames.dashboard.state import DashboardState
from flowgames.dashboard.workers import (
    ActuatorWorker,
    CameraWorker,
    TorqueWorker,
    Worker,
)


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
