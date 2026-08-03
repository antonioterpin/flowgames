"""Focused tests for actuator-launcher configuration contracts."""

from __future__ import annotations

import pytest

from flowgames.actuation import actuator_launcher


def test_port_detection_rejects_non_string_actuator_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject an invalid model before using it as a hardware-class key."""
    monkeypatch.setattr(actuator_launcher, "RUN_ON_HARDWARE", True)
    config = {"detect_port": True, "actuator_model": None}

    with pytest.raises(ValueError, match="actuator_model must be a string"):
        actuator_launcher._resolve_actuator_port(config)
