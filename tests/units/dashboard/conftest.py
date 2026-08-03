"""Fixtures shared by the dashboard tests."""

import pytest

from flowgames.dashboard.state import DashboardState


@pytest.fixture
def dashboard_state() -> DashboardState:
    """A fresh dashboard state with short torque and motor windows.

    Short windows keep the rolling buffers cheap; no test here depends on
    the window length itself.
    """
    return DashboardState(torque_window=8, motor_window=8)
