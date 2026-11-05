"""Force and torque references share rolling-window acceptance."""

import math
from typing import Any

import numpy as np
import pytest

from experiments.foil_control.setup_v1.force_reference import (
    collect_force_reference,
)
from experiments.shared import data_collection
from flowgames.environment.state import FlowGamesEnvironmentState

_SETTINGS = {
    "window_size": 3,
    "stable_after": 1.0,
    "stability_range": [[4.0, 4.0], [6.0, 6.0]],
}


def test_force_and_torque_references_accept_the_same_samples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A disturbance restarts the same timer for both sensor types."""
    force = FlowGamesEnvironmentState(agents={})
    torque = FlowGamesEnvironmentState(agents={})
    forces: dict[str, float] = {}
    torques: dict[str, float] = {}
    samples = [
        (0, 5),
        (0.1, 5),
        (0.2, 5),
        (1, 100),
        (1.1, 5),
        (1.2, 5),
        (1.3, 5),
        (2, 5.5),
        (2.4, 5),
    ]
    for timestamp, value in samples:
        monkeypatch.setattr(
            data_collection.time, "monotonic", lambda: timestamp
        )
        force, forces = collect_force_reference(
            force, [value, value], **_SETTINGS
        )
        torque, torques = data_collection.collect_torque_reference(
            torque,
            value,
            torque_topic="torque",
            output_key="torque_reference",
            window_size=3,
            stable_after=1.0,
            stability_range=(4.0, 6.0),
        )
        assert (
            bool(forces) == bool(torques) == (timestamp == 2.4)
        ), "Require the same uninterrupted acceptance interval"
    assert (
        forces["force_reference_lift_mn"] == torques["torque_reference"]
    ), "Use the same final window mean"
    assert (
        forces["force_reference_n_readings"] == 3
    ), "Retain only the last window"
    assert forces["force_reference_drag_std_mn"] == pytest.approx(
        np.std([5, 5.5, 5])
    ), "Summarize the accepted window"
    assert force.extra == {
        "ready": True,
        **forces,
    }, "Keep reference metrics and release temporary state"


@pytest.mark.parametrize("reading", [[math.nan, 1], [1, math.inf], [1], []])
def test_invalid_readings_cannot_complete_a_reference(
    monkeypatch: pytest.MonkeyPatch, reading: list[float]
) -> None:
    """An invalid pair discards the window and restarts its timer."""
    state = FlowGamesEnvironmentState(agents={})
    samples: list[tuple[float, Any]] = [
        (0, [5, 5]),
        (0.1, [5, 5]),
        (0.2, [5, 5]),
        (1.3, reading),
        (5, reading),
        (6, [5, 5]),
        (6.1, [5, 5]),
        (6.2, [5, 5]),
        (7.1, [5, 5]),
        (7.3, [5, 5]),
    ]
    for timestamp, value in samples:
        monkeypatch.setattr(
            data_collection.time, "monotonic", lambda: timestamp
        )
        state, metrics = collect_force_reference(state, value, **_SETTINGS)
        assert bool(metrics) == (
            timestamp == 7.3
        ), "Require a fresh full window and stable interval after invalid data"


def test_both_force_means_must_be_in_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Separate lift and drag bounds must both hold."""
    state = FlowGamesEnvironmentState(agents={})
    settings = {
        **_SETTINGS,
        "window_size": 1,
        "stability_range": [[4, 10], [6, 20]],
    }
    for timestamp, value in [
        (0, [5, 15]),
        (0.9, [5, 25]),
        (2, [5, 15]),
        (2.9, [5, 15]),
        (3.1, [5, 15]),
    ]:
        monkeypatch.setattr(
            data_collection.time, "monotonic", lambda: timestamp
        )
        state, metrics = collect_force_reference(state, value, **settings)
        assert bool(metrics) == (
            timestamp == 3.1
        ), "A drag disturbance restarts acceptance even with valid lift"


def test_successive_references_replace_the_previous_baseline() -> None:
    """Every reset replaces the reference using fresh samples."""
    state = FlowGamesEnvironmentState(agents={})
    settings = {**_SETTINGS, "window_size": 1, "stable_after": 0.0}
    for value in (4.5, 5.5):
        state = state.remove_extra_keys(["ready"])
        state, metrics = collect_force_reference(
            state, [value, value], **settings
        )
        assert state.extra == {
            "ready": True,
            **metrics,
        }, "Release temporary collection state"
        assert (
            metrics["force_reference_lift_mn"] == value
        ), "Replace the previous reference"


def test_reused_sensor_buffer_does_not_change_previous_samples() -> None:
    """Retain readings when a publisher reuses its array."""
    state = FlowGamesEnvironmentState(agents={})
    buffer = np.array([4.0, 4.0])
    for value in (4.0, 5.0, 6.0):
        buffer[:] = value
        state, metrics = collect_force_reference(
            state, buffer, **{**_SETTINGS, "stable_after": 0.0}
        )
    assert (
        metrics["force_reference_lift_mn"] == 5.0
    ), "Average the original readings"
