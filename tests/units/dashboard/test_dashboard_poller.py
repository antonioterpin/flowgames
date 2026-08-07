"""Tests for the dashboard's observer poller.

The poller pulls env observations as the async ``dashboard`` agent and fills
the UI state: fresh-only ingest (a re-polled value is not a new sample),
native-unit conversion of the commanded trace, NaN-free feedback rows,
lifecycle-to-badge status mapping, and arrival-count-based rate badges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from flowgames.dashboard import poller as poller_mod
from flowgames.dashboard.poller import DashboardPoller
from flowgames.dashboard.state import DashboardState
from flowgames.dashboard.wiring import DashboardPlan


@dataclass
class _Status:
    state: str
    error_message: str | None = None


def _plan() -> DashboardPlan:
    """A minimal plan: one torque node, two actuators, the camera."""
    plan = DashboardPlan()
    plan.topic_nodes = {
        "/torque_1/value": "torque_1",
        "/myactuator/feedback": "myactuator",
        "/apisqueen/action": "apisqueen",
        "/camera/images": "camera",
    }
    plan.actuator_motors = {"myactuator": [1, 19], "apisqueen": [0, 1, 2]}
    plan.actuator_feedback = {"myactuator": True, "apisqueen": False}
    plan.norm_max = {
        "myactuator": {1: 1000.0, 19: 1000.0},
        "apisqueen": {0: 1.0, 1: 1.0, 2: 1.0},
    }
    plan.poll_hz = 80.0
    return plan


def _poller(
    state: DashboardState,
    statuses: dict[str, _Status] | None = None,
) -> DashboardPoller:
    return DashboardPoller(
        get_obs=lambda _agent: {"ready": False},
        component_status=lambda: statuses or {},
        state=state,
        plan=_plan(),
    )


def test_fresh_torque_lands_in_the_window(
    dashboard_state: DashboardState,
) -> None:
    """A fresh torque sample is appended; a stale one is not."""
    poller = _poller(dashboard_state)
    poller._ingest({"/torque_1/value": 0.25}, fresh={"/torque_1/value"})
    poller._ingest({"/torque_1/value": 0.30}, fresh=set())  # stale re-poll
    samples = dashboard_state.torque_snapshot()["torque_1"]
    assert [v for _, v in samples] == [0.25], (
        "only the fresh sample may enter the plot window"
    )


def test_feedback_rows_carry_the_native_commanded_value(
    dashboard_state: DashboardState,
) -> None:
    """The commanded trace is the action echo scaled to native units."""
    poller = _poller(dashboard_state)
    # Action echo first (normalized, motor order), then the feedback (RPM).
    poller._ingest(
        {"/myactuator/action": np.array([0.3, -0.1])},
        fresh={"/myactuator/action"},
    )
    poller._ingest(
        {"/myactuator/feedback": np.array([295.0, -98.0])},
        fresh={"/myactuator/feedback"},
    )
    rows = dashboard_state.motor_hist_snapshot()
    assert [r[1:] for r in rows["myactuator/1"]] == [(300.0, 295.0)], "the row pairs the RPM command with its feedback"
    assert [r[1:] for r in rows["myactuator/19"]] == [(-100.0, -98.0)], "negative commands convert to native units too"


def test_nan_feedback_becomes_none(dashboard_state: DashboardState) -> None:
    """A stale (NaN) feedback reading must not reach the JSON layer."""
    poller = _poller(dashboard_state)
    poller._ingest(
        {"/myactuator/feedback": np.array([np.nan, 50.0])},
        fresh={"/myactuator/feedback"},
    )
    rows = dashboard_state.motor_hist_snapshot()
    assert rows["myactuator/1"][0][2] is None, "NaN feedback must become None"
    assert rows["myactuator/19"][0][2] == 50.0, "a finite reading passes through"


def test_feedbackless_actuator_plots_its_command_echo(
    dashboard_state: DashboardState,
) -> None:
    """The ESC has no overlay: its rows are (command, None) on each echo."""
    poller = _poller(dashboard_state)
    poller._ingest(
        {"/apisqueen/action": np.array([-0.25, 0.0, 0.1])},
        fresh={"/apisqueen/action"},
    )
    rows = dashboard_state.motor_hist_snapshot()
    assert [r[1:] for r in rows["apisqueen/0"]] == [(-0.25, None)], "the ESC row carries the command echo and no feedback"
    assert [r[1:] for r in rows["apisqueen/2"]] == [(0.1, None)], "every position maps to its motor id"


def test_composite_renders_when_flow_is_fresh(
    dashboard_state: DashboardState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The camera JPEG re-renders on a fresh flow, from the latest pair."""
    rendered: list[tuple[Any, Any]] = []
    monkeypatch.setattr(
        poller_mod,
        "compose_jpeg",
        lambda image, flow, target_h: rendered.append((image, flow))
        or b"jpeg",
    )
    poller = _poller(dashboard_state)
    pair = np.dstack([np.zeros((4, 4)), np.ones((4, 4))])
    flow = np.zeros((2, 2, 2))
    poller._ingest({"/camera/images": pair}, fresh={"/camera/images"})
    assert dashboard_state.get_camera() is None, (
        "an image alone renders nothing: the composite needs the flow"
    )
    poller._ingest({"/camera/flow": flow}, fresh={"/camera/flow"})
    assert dashboard_state.get_camera() == b"jpeg", "a fresh flow must re-render the composite"
    assert rendered[0][0] == pytest.approx(np.ones((4, 4))), (
        "the composite uses the second frame of the latest pair"
    )


def test_composite_render_is_capped_without_dropping_ingest(
    dashboard_state: DashboardState, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 100 Hz camera stream renders at 10 Hz, independently of ingest."""
    rendered: list[float] = []
    monkeypatch.setattr(
        poller_mod,
        "compose_jpeg",
        lambda image, flow, target_h: rendered.append(float(flow[0, 0, 0]))
        or b"jpeg",
    )
    poller = DashboardPoller(
        get_obs=lambda _agent: {"ready": False},
        component_status=lambda: {},
        state=dashboard_state,
        plan=_plan(),
        render_hz=10.0,
    )
    pair = np.dstack([np.zeros((2, 2)), np.ones((2, 2))])
    poller._ingest({"/camera/images": pair}, {"/camera/images"}, now=0.0)
    for step in range(100):
        flow = np.full((2, 2, 2), float(step))
        poller._ingest({"/camera/flow": flow}, {"/camera/flow"}, now=step / 100)

    assert 9 <= len(rendered) <= 11, "100 Hz input must not cause 100 JPEGs/s"
    assert rendered[-1] >= 90, "renders must continue using recent flow fields"


def test_status_badges_mirror_the_env_lifecycle(
    dashboard_state: DashboardState,
) -> None:
    """ready -> ok; starting/processing -> starting; fatal -> error + msg."""
    statuses = {
        "torque_1": _Status("ready"),
        "myactuator": _Status("starting"),
        "maxon": _Status("processing"),
        "camera": _Status("fatal", "lens missing"),
        "apisqueen": _Status("terminated"),
    }
    poller = _poller(dashboard_state, statuses)
    poller._update_status()
    status = dashboard_state.status_snapshot()
    assert status["torque_1"] == "ok", "a ready component shows online"
    assert status["myactuator"] == "starting", "a starting component shows starting"
    assert status["maxon"] == "starting", "processing maps to starting"
    assert status["camera"] == "error: lens missing", "a fatal component shows the error message"
    assert status["apisqueen"] == "off", "a terminated component shows off"


def test_rates_come_from_arrival_count_deltas(
    dashboard_state: DashboardState,
) -> None:
    """The badge rate is the env-side count delta over the window."""
    poller = _poller(dashboard_state)
    poller._ingest_counts([("/torque_1/value", 0)], now=100.0)
    poller._ingest_counts([("/torque_1/value", 100)], now=102.0)
    assert dashboard_state.rate_snapshot()["torque_1"] == pytest.approx(50.0), "the rate is the count delta over the window"
