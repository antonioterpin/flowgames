"""Foil devices configuration tests."""

from __future__ import annotations

from typing import Any

import pytest

from experiments.foil_control.setup_v1.configs.network import (
    Nodes,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.shared.composition import load_shared_config
from flowgames.actuation import launch_actuator
from flowgames.loadcell.load_cell_launcher import (
    launch_load_cell,
)

from .support import (
    _processes,
)


@pytest.mark.parametrize(
    ("node", "launch_fn_name", "launch_fn", "shared", "run_settings"),
    [
        (
            Nodes.FOIL,
            "launch_actuator",
            launch_actuator,
            "kstx06plus",
            {
                "on_overcurrent": "continue",
                "max_overcurrent_trips": 2,
                "max_angle_deg": 7.5,
            },
        ),
        (
            Nodes.LOADCELL,
            "launch_load_cell",
            launch_load_cell,
            "load_cell",
            {},
        ),
    ],
)
def test_each_device_runs_on_its_shared_config(
    node: str,
    launch_fn_name: str,
    launch_fn: object,
    shared: str,
    run_settings: dict[str, Any],
) -> None:
    """The foil and the load cell are the shared devices.

    The foil takes only the run's over-current settings and its joint
    range on top.
    """
    process = _processes()[node]

    assert (
        process["launch_fn_name"] == launch_fn_name
    ), f"{node} must launch with {launch_fn_name}, got {process}"
    assert (
        launcher_fns[launch_fn_name] is launch_fn
    ), f"{launch_fn_name} must be registered as the device's own launcher"
    expected = {**load_shared_config(shared), **run_settings}
    assert (
        process["config"] == expected
    ), f"{node} must run on {shared}.yaml plus {run_settings}, got {process}"


def test_the_propellers_run_on_the_shared_myactuator_config() -> None:
    """Their IDs and full-scale speeds join myactuator.yaml; nothing else.

    Their speeds are logged, not published: no one subscribes to them.
    """
    process = _processes()[Nodes.PROPELLERS]

    assert (
        process["launch_fn_name"] == "launch_actuator"
    ), f"The propellers must launch as an actuator, got {process}"
    expected = {
        **load_shared_config("myactuator"),
        "motor_ids": [19, 22],
        "max_actuation_speed": [300.0, 250.0],
        "publish_feedback": False,
    }
    assert (
        process["config"] == expected
    ), f"Expected {expected}, got {process['config']}"
