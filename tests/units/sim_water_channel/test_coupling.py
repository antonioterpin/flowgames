"""Sim backends couple to the water channel only via settings.CHANNEL_RPC.

The actuator pushes its applied command into the channel and the torque sensor
pulls the resulting torque -- entirely through the RPC state server, with no
TinyROS network and nothing added to the hardware config classes. With
CHANNEL_RPC unset, the backends stay fully self-contained.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from flowgames import settings
from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.sim.ideal import ActuatorSim
from flowgames.sim_water_channel.rpc import ChannelStateServer
from flowgames.torque.sim.sinusoid import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensorConfig


def _drag_law(
    sim_params: dict[str, Any],
    actuators: dict[str, Any],
    sensors: dict[str, Any],
    state: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Torque proportional to the actuator named 'maxon' (first element)."""
    cmd = actuators.get("maxon")
    if cmd is None:
        return {"torque": None}, state
    return {"torque": 4.0 * float(cmd[0])}, state


@pytest.fixture
def channel_address(pick_free_port: Callable[[], int]) -> Any:
    """Run a channel server with the drag law; yield its address."""
    server = ChannelStateServer(
        update_state_fn=_drag_law,
        sim_params={},
        sensor_topics=["torque"],
        port=pick_free_port(),
    )
    server.start()
    try:
        yield f"127.0.0.1:{server.port}"
    finally:
        server.close()


def test_actuator_push_drives_torque_pull(
    channel_address: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pushed command flows through the channel to the torque reading."""
    monkeypatch.setattr(settings, "CHANNEL_RPC", channel_address)

    actuator = ActuatorSim(ActuatorConfig(name="maxon"))
    sensor = TorqueSensorSim(
        TorqueSensorConfig(name="torque", sim_config={"sin_amplitude": 0.0})
    )
    sensor.start()
    try:
        actuator.apply({1: 0.25})
        assert sensor.read_measurement() == pytest.approx(
            1.0
        ), "The channel must carry the pushed command to the sensor."
        actuator.apply({1: -0.5})
        assert sensor.read_measurement() == pytest.approx(
            -2.0
        ), "A second push must be reflected in the next reading."
    finally:
        sensor.stop()
        actuator.stop()


def test_uncoupled_backends_are_self_contained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With CHANNEL_RPC unset, no client is created and reads still work."""
    monkeypatch.setattr(settings, "CHANNEL_RPC", None)

    actuator = ActuatorSim(ActuatorConfig(name="maxon"))
    sensor = TorqueSensorSim(
        TorqueSensorConfig(name="torque", sim_config={"sin_amplitude": 0.0})
    )
    sensor.start()
    actuator.apply({1: 0.25})  # must not attempt any RPC connection
    assert (
        sensor._channel_client is None
    ), f"CHANNEL_RPC unset must leave no client, got {sensor._channel_client}"
    assert sensor.read_measurement() == pytest.approx(
        0.0
    ), "An uncoupled sensor still reads, and reads zero."
    sensor.stop()
    actuator.stop()
