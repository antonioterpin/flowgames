"""Tests for ``TorqueSensorConfig`` validation.

``TorqueSensorConfig`` is the backend-independent config every torque
sensor is built from, so its validation runs without any device
attached. Backend-specific behavior lives in ``hw/`` and ``sim/``.
"""

from typing import Any

import pytest

from flowgames.torque.torque_sensor import TorqueSensorConfig


@pytest.mark.parametrize("baudrate", [-1, 10, 115200.5, "9600", None])
def test_config_rejects_invalid_baudrate(baudrate: Any) -> None:
    """Invalid baudrate is rejected at config creation time."""
    with pytest.raises(ValueError, match="baud_rate must be 38400"):
        TorqueSensorConfig.from_config({"baud_rate": baudrate})


@pytest.mark.parametrize("timeout", [-1, 0, "1", None])
def test_config_rejects_invalid_timeout(timeout: Any) -> None:
    """Invalid timeout raises ValueError."""
    with pytest.raises(ValueError, match="timeout must be a positive"):
        TorqueSensorConfig.from_config({"port": "tmp", "timeout": timeout})
