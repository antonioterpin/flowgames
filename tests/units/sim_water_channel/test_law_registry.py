"""Tests for the simulated water channel's torque-law registry.

``get_law`` is how a YAML/subprocess-driven sim run selects a law: a
Python function cannot ride through a Hydra config, so the config names a
registry key instead. That makes the registry part of the configuration
surface -- a renamed or dropped key breaks a run at launch -- and the
lookup's failure message the only guidance a user gets.
"""

from __future__ import annotations

import pytest

from flowgames.sim_water_channel.foil_force import foil_force_law
from flowgames.sim_water_channel.laws import (
    LAWS,
    factored_drag_law,
    get_law,
    resonant_drag_law,
)
from flowgames.sim_water_channel.wake_coupled import wake_coupled_drag_law

_EXPECTED = {
    "resonant_drag": resonant_drag_law,
    "factored_drag": factored_drag_law,
    "wake_coupled_drag": wake_coupled_drag_law,
    "foil_force": foil_force_law,
}


def test_registry_maps_every_documented_name_to_its_law() -> None:
    """The registry's keys and targets are the configuration surface.

    Configs name these keys, so both the set of names and what each one
    resolves to are pinned here rather than left to follow a rename.
    """
    assert LAWS == _EXPECTED, (
        "The registry is the configuration surface and must not drift, got"
        f" {LAWS}"
    )


@pytest.mark.parametrize("name", sorted(_EXPECTED))
def test_get_law_resolves_a_registered_name(name: str) -> None:
    """A registered name yields the very function the registry holds."""
    assert get_law(name) is _EXPECTED[name], (
        f"{name} must resolve to the very function the registry holds, got"
        f" {get_law(name)}"
    )


def test_get_law_rejects_an_unknown_name_and_lists_the_alternatives() -> None:
    """An unknown name fails with the available names in the message.

    The registry is only reachable by string from a config, so the error
    has to say what could have been meant.
    """
    with pytest.raises(ValueError, match="brownian_drag") as excinfo:
        get_law("brownian_drag")

    message = str(excinfo.value)
    assert (
        "brownian_drag" in message
    ), f"The error must list the available names, got {message}"
    for name in _EXPECTED:
        assert (
            name in message
        ), f"The error must list the available law {name!r}, got: {message}"
    assert excinfo.value.__cause__ is None, (
        "The KeyError is suppressed with 'from None' so the traceback "
        "shows the actionable message alone"
    )
