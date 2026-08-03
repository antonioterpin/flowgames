"""Fixtures wiring MyActuator hardware tests to the fake canlib stack."""

from collections.abc import Callable, Generator
from typing import Any

import pytest

from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from tests.support.fake_canlib import FakeCanlib, FakeChannel, patch_canlib


@pytest.fixture
def fake_ch() -> FakeChannel:
    """A fresh fake CAN channel."""
    return FakeChannel()


@pytest.fixture
def fake_canlib(fake_ch: FakeChannel) -> FakeCanlib:
    """A fake canlib module wired to the fake channel."""
    return FakeCanlib(fake_ch)


@pytest.fixture
def patched_canlib(
    monkeypatch: pytest.MonkeyPatch, fake_canlib: FakeCanlib
) -> FakeCanlib:
    """Patch canlib refs so no Kvaser driver is required."""
    return patch_canlib(monkeypatch, fake_canlib)


@pytest.fixture
def make_actuator_config() -> Callable[..., ActuatorConfigMyActuator]:
    """Factory for a minimal MyActuator config with per-test overrides."""

    def _make(
        motor_ids: tuple[int, ...] = (1,),
        max_actuation_speed: float | tuple[float, ...] = 60.0,
        **kwargs: Any,
    ) -> ActuatorConfigMyActuator:
        return ActuatorConfigMyActuator(
            name="myactuator",
            actuator_model="MyActuator",
            motor_ids=motor_ids,
            max_actuation_speed=max_actuation_speed,
            read_timeout_ms=10,
            inter_frame_delay_s=0.0,
            **kwargs,
        )

    return _make


@pytest.fixture
def make_actuator(
    patched_canlib: FakeCanlib,
    make_actuator_config: Callable[..., ActuatorConfigMyActuator],
) -> Generator[Callable[..., Any], None, None]:
    """Factory building actuators on the fake bus, closed in teardown.

    Depending on ``patched_canlib`` guarantees construction hits the fake
    channel, and every actuator built through the factory is closed even
    when the test body fails, so no RX thread outlives its test.
    """
    from flowgames.actuation.hw.myactuator.actuator import ActuatorMyActuator

    created: list[Any] = []

    def _make(**cfg_kw: Any) -> Any:
        act = ActuatorMyActuator(make_actuator_config(**cfg_kw))
        created.append(act)
        return act

    yield _make
    for act in created:
        act.close()
