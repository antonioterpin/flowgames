"""The payload a sim actuator pushes to the simulated water channel.

The base ``ActuatorSim`` pushes the applied command's values ordered by
motor id -- fine for a single-motor node, but it drops motor identity.
``ActuatorSimMyActuator`` drives every CAN motor of a setup from one node
and different teams command disjoint id subsets, so it overrides the
payload with its complete physical output: speed in RPM per CAN id, so a
subset push cannot erase the other teams' motors and the channel law can
attribute every trajectory.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from flowgames import settings
from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.hw.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.sim.ideal import ActuatorSim
from flowgames.actuation.sim.myactuator import ActuatorSimMyActuator
from flowgames.sim_water_channel.rpc import ChannelStateServer


def _myactuator(
    motor_ids: tuple[int, ...] = (1, 2, 19),
    max_actuation_speed: tuple[float, ...] = (150.0, 150.0, 800.0),
) -> ActuatorSimMyActuator:
    """Build a simulated MyActuator over the given CAN ids."""
    return ActuatorSimMyActuator(
        ActuatorConfigMyActuator(
            name="motors",
            actuator_model="MyActuator",
            motor_ids=motor_ids,
            max_actuation_speed=max_actuation_speed,
        )
    )


def test_base_payload_is_the_command_ordered_by_motor_id() -> None:
    """The generic sim actuator keeps its id-sorted value list."""
    actuator = ActuatorSim(ActuatorConfig(name="maxon"))
    payload = actuator._channel_payload({2: 0.5, 1: 0.25})
    assert payload == [
        0.25,
        0.5,
    ], f"The base payload is the id-sorted value list, got {payload}"


def test_myactuator_payload_is_rpm_keyed_by_can_id() -> None:
    """The MyActuator payload maps every CAN id to its speed in RPM."""
    actuator = _myactuator()
    actuator.apply({1: 0.5})
    payload = actuator._channel_payload({1: 0.5})
    assert payload == {
        "1": 75.0,
        "2": 0.0,
        "19": 0.0,
    }, f"The payload must be RPM keyed by CAN id, got {payload}"


def test_myactuator_payload_keeps_uncommanded_motors() -> None:
    """A subset command leaves the other motors' state in the payload."""
    actuator = _myactuator()
    actuator.apply({1: 0.5})
    actuator.apply({19: 1.0})
    payload = actuator._channel_payload({19: 1.0})
    assert payload == {"1": 75.0, "2": 0.0, "19": 800.0}, (
        "A subset push must carry the full state, not erase the other"
        f" teams' motors; got {payload}"
    )


def test_myactuator_push_reaches_the_channel_with_identity(
    pick_free_port: Callable[[], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real RPC coupling the channel sees the full RPM state."""
    seen: list[dict[str, Any]] = []

    def recording_law(
        sim_params: dict[str, Any],
        actuators: dict[str, Any],
        sensors: dict[str, Any],
        state: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Record every actuator payload and publish a constant torque."""
        seen.append(dict(actuators))
        return {"torque": 0.0}, state

    server = ChannelStateServer(
        update_state_fn=recording_law,
        sim_params={},
        sensor_topics=["torque"],
        port=pick_free_port(),
        # One law call per push, so the recorded payload is the pushed one
        # rather than whatever a tick happened to sample. This checks the
        # payload's shape and identity keys, not the pacing.
        advance_on_push=True,
    )
    server.start()
    monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")
    actuator = _myactuator()
    try:
        actuator.apply({1: 0.5})
        actuator.apply({19: 1.0})
    finally:
        actuator.stop()
        server.close()

    assert seen[-1] == {"motors": {"1": 75.0, "2": 0.0, "19": 800.0}}, (
        "The channel must receive the full identity-keyed RPM state,"
        f" got {seen[-1]}"
    )


def test_feedback_subset_keeps_propellers_in_simulated_physics() -> None:
    """Omitting propeller telemetry must not remove their physical output."""
    actuator = ActuatorSimMyActuator(
        ActuatorConfigMyActuator(
            actuator_model="MyActuator",
            motor_ids=(3, 4, 5, 8, 20),
            feedback_motor_ids=[3, 4, 5],
            max_actuation_speed=(150, 150, 150, 200, 200),
        )
    )
    actuator.apply({8: -1.0, 20: 1.0})
    assert actuator.get_feedback().tolist() == [
        0.0,
        0.0,
        0.0,
    ], "Telemetry must contain only cylinders."
    assert actuator._channel_payload({}) == {
        "3": 0.0,
        "4": 0.0,
        "5": 0.0,
        "8": -200.0,
        "20": 200.0,
    }, "Both propellers must continue driving the simulated water."
    actuator.stop()
