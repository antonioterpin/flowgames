"""Tests for the Component base class callback registration system.

Verifies the contract that Component.register_callbacks() attaches
component methods to a publisher instance, delegates calls correctly,
and raises on name collisions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from flowgames.component import Component


class DummyPublisher:
    """A dummy publisher that doesn't actually publish anything."""

    def __init__(self) -> None:
        """Initializes the DummyPublisher."""
        self.component = DummyComponent()
        # Register callbacks onto the publisher class.
        self.component.register_callbacks(self)


class DummyComponent(Component):
    """A minimal concrete component used for tests."""

    def __init__(self) -> None:
        """Initializes the DummyComponent."""
        self.counter = 0

    def get_callbacks(self) -> dict[str, Callable[..., Any]]:
        """Return the callbacks for this component."""
        return {"inc": self.inc, "get": self.get}

    def inc(self, i: int) -> int:
        """Increments the internal counter and returns its value."""
        self.counter += i
        return self.counter

    def get(self) -> int:
        """Returns the current value of the internal counter."""
        return self.counter


def test_register_callbacks_attaches_to_publisher_class() -> None:
    """Test that callbacks are attached to the publisher class."""
    pub = DummyPublisher()
    assert hasattr(pub, "inc"), "inc callback not attached to publisher class"
    assert hasattr(pub, "get"), "get callback not attached to publisher class"
    assert callable(pub.inc), "inc is not callable on publisher class"  # type: ignore[attr-defined]
    assert callable(pub.get), "get is not callable on publisher class"  # type: ignore[attr-defined]


def test_callbacks_delegate_to_component_equivalently() -> None:
    """Test that callbacks on publisher delegate to component correctly."""
    pub = DummyPublisher()

    # Calling via publisher should behave like calling via component
    assert pub.get() == pub.component.get() == 0, (  # type: ignore[attr-defined]
        "Initial counter value mismatch"
    )

    assert pub.inc(2) == pub.component.get() == 2, (  # type: ignore[attr-defined]
        "Counter value mismatch after inc(2)"
    )
    assert pub.inc(3) == pub.component.get() == 5, (  # type: ignore[attr-defined]
        "Counter value mismatch after inc(3)"
    )

    # Ensure component state was modified (not publisher state)
    assert pub.component.counter == 5, "Component counter value incorrect"


def test_register_callbacks_raises_on_name_collision() -> None:
    """Test that registering callbacks raises an error on name collision."""

    class PublisherWithExisting:
        inc = object()  # collision on purpose

    comp = DummyComponent()
    with pytest.raises(AttributeError, match="already exists"):
        comp.register_callbacks(PublisherWithExisting)
