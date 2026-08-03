"""Tests for dashboard lifecycle and hide-what-is-not-detected behavior.

Three layers cooperate so absent hardware never shows up:

* ``_build_layout`` drops actuators whose motor list is empty (nothing
  configured or the startup scan found nothing), so no dead panel renders.
* ``_start_workers`` spawns no worker for them and reports ``missing`` so the
  UI's not-detected strip can say why.
* ``Worker.run`` classifies a *setup* failure as ``missing`` (hidden by the
  frontend) but a failure after setup as ``error`` (stays visible: hardware
  that WAS there and broke must not silently disappear).
"""

import pytest

from tests.hw_diagnostics.dashboard import app
from tests.hw_diagnostics.dashboard.state import DashboardState
from tests.hw_diagnostics.dashboard.workers import (
    ActuatorWorker,
    CameraWorker,
    TorqueWorker,
    Worker,
)


def _state() -> DashboardState:
    return DashboardState(torque_window=8, motor_window=8)


class _SetupFails(Worker):
    def setup(self) -> None:
        raise RuntimeError("no such device")


class _LoopFails(Worker):
    def loop(self) -> None:
        raise RuntimeError("cable pulled")


# ---- _build_layout -------------------------------------------------------


def test_layout_drops_actuators_without_motors() -> None:
    """An enabled actuator with no motors renders no panel at all."""
    layout = app._build_layout(
        {
            "actuators": [
                {"name": "myactuator", "enabled": True, "motors": []},
                {
                    "name": "maxon",
                    "enabled": True,
                    "motors": [{"id": 1, "label": "m"}],
                },
                {
                    "name": "apisqueen",
                    "enabled": False,
                    "motors": [{"id": 0, "label": "p"}],
                },
            ]
        }
    )
    assert [a["name"] for a in layout["actuators"]] == ["maxon"]


def test_layout_passes_hidden_ids_through() -> None:
    """The scan's hidden ids reach the template for the panel note."""
    layout = app._build_layout(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "motors": [{"id": 11, "label": "p11"}],
                    "hidden_ids": [1, 2],
                }
            ]
        }
    )
    assert layout["actuators"][0]["hidden_ids"] == [1, 2]


def test_layout_groups_motors_by_id_ranges() -> None:
    """Groups bucket motors by id range; leftovers land in "other"."""
    layout = app._build_layout(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "groups": [
                        {
                            "label": "cylinders",
                            "motor_label": "cylinder",
                            "min": 1,
                            "max": 18,
                        },
                        {
                            "label": "propellers",
                            "motor_label": "propeller",
                            "min": 19,
                            "max": 24,
                        },
                        {
                            "label": "seeding device",
                            "motor_label": "seeding",
                            "min": 25,
                            "max": 30,
                        },
                    ],
                    "motors": [
                        {"id": 31, "label": "motor 31"},
                        {"id": 2, "label": "cylinder 2"},
                        {"id": 19, "label": "propeller 19"},
                        {"id": 26, "label": "seeding 26"},
                        {"id": 1, "label": "cylinder 1"},
                    ],
                }
            ]
        }
    )
    groups = layout["actuators"][0]["groups"]
    assert [g["label"] for g in groups] == [
        "cylinders",
        "propellers",
        "seeding device",
        "other",
    ]
    # Sorted by id within each group.
    assert [[m["id"] for m in g["motors"]] for g in groups] == [
        [1, 2],
        [19],
        [26],
        [31],
    ]


def test_layout_drops_empty_groups() -> None:
    """A group whose id range caught no motor renders no section."""
    layout = app._build_layout(
        {
            "actuators": [
                {
                    "name": "myactuator",
                    "enabled": True,
                    "groups": [
                        {"label": "cylinders", "min": 1, "max": 18},
                        {"label": "propellers", "min": 19, "max": 24},
                    ],
                    "motors": [{"id": 3, "label": "cylinder 3"}],
                }
            ]
        }
    )
    groups = layout["actuators"][0]["groups"]
    assert [g["label"] for g in groups] == ["cylinders"]


def test_layout_without_groups_yields_one_unlabeled_group() -> None:
    """Actuators with no groups render a single flat grid (no heading)."""
    motors = [{"id": 0, "label": "propeller A"}, {"id": 1, "label": "b"}]
    layout = app._build_layout(
        {
            "actuators": [
                {"name": "apisqueen", "enabled": True, "motors": motors}
            ]
        }
    )
    assert layout["actuators"][0]["groups"] == [
        {"label": None, "motors": motors}
    ]


# ---- _start_workers ------------------------------------------------------


def test_start_workers_skips_motorless_actuator_and_reports_missing(
    monkeypatch,
) -> None:
    """No worker spawns for a motorless actuator; its status says why."""
    spawned: list[str] = []
    monkeypatch.setattr(app, "_spawn", lambda w: spawned.append(w.node_name))
    state = _state()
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
        state,
    )
    assert spawned == ["maxon"]
    status = state.status_snapshot()
    assert status["myactuator"] == "missing: no motors answered on CAN ch 0"
    assert status["apisqueen"] == "off"


# ---- Worker.run status classification ------------------------------------


def test_setup_failure_reports_missing() -> None:
    """A worker whose setup raises reports ``missing`` (frontend hides it)."""
    state = _state()
    _SetupFails("maxon", state).run()
    assert state.status_snapshot()["maxon"] == "missing: no such device"


def test_loop_failure_after_setup_reports_error() -> None:
    """A worker that breaks after coming online stays visible as an error."""
    state = _state()
    _LoopFails("torque_1", state).run()
    assert state.status_snapshot()["torque_1"] == "error: cable pulled"


def test_torque_loop_rejects_use_before_setup() -> None:
    """Torque acquisition fails clearly when setup has not run."""
    worker = TorqueWorker("torque_1", _state(), {"rate_hz": 50})

    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker.loop()


def test_actuator_loop_rejects_use_before_setup() -> None:
    """Actuator commands fail clearly when setup has not run."""
    worker = ActuatorWorker(
        "maxon", _state(), {"rate_hz": 30, "motors": [{"id": 1}]}
    )

    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker.loop()


def test_camera_loops_reject_use_before_setup() -> None:
    """Camera acquisition and estimation require successful setup."""
    worker = CameraWorker("camera", _state(), {"rate_hz": 5})

    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker._grab_loop()
    with pytest.raises(RuntimeError, match="requires successful setup"):
        worker.loop()
