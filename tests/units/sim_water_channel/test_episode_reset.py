"""Episode reset regression tests for open-loop channel simulation."""

from __future__ import annotations

from typing import Any

import numpy as np

from flowgames.sim_water_channel.channel import SimWaterChannel
from flowgames.sim_water_channel.laws import factored_drag_law


def _channel() -> SimWaterChannel:
    """Build the setup-v0 factored-drag channel at a compact test rate."""
    return SimWaterChannel(
        update_state_fn=factored_drag_law,
        sim_params={
            "actuator_key": "cylinder",
            "window_s": 0.5,
            "update_hz": 20.0,
            "f_low": 1.0,
            "f_high": 3.0,
        },
        sensor_topics=["torque"],
    )


def _episode(channel: SimWaterChannel) -> tuple[list[Any], list[float]]:
    """Drive one deterministic command trajectory and derive its rewards."""
    torque: list[Any] = []
    rewards: list[float] = []
    for step in range(30):
        command = float(np.sin(2.0 * np.pi * step / 20.0))
        channel.set_actuators({"cylinder": command})
        value = channel.snapshot()["torque"]
        torque.append(value)
        rewards.append(0.0 if value is None else -float(value))
    return torque, rewards


def test_identical_episodes_have_identical_torque_and_reward() -> None:
    """Reset makes repeated setup-v0 trajectories deterministic."""
    channel = _channel()

    first_torque, first_reward = _episode(channel)
    channel.reset()
    second_torque, second_reward = _episode(channel)

    assert (
        second_torque == first_torque
    ), "Identical commands after reset must produce identical torque."
    assert (
        second_reward == first_reward
    ), "Identical torque after reset must produce identical rewards."


def test_reset_clears_commands_sensors_logical_time_and_history() -> None:
    """Channel reset clears both public values and factored-law internals."""
    channel = _channel()
    _episode(channel)
    assert channel.actuator_values, "The episode should populate commands."
    assert (
        channel.sensor_values["torque"] is not None
    ), "The factored-law window should produce torque before reset."
    assert (
        channel.state_values.get("step", 0) > 0
    ), "The episode should advance logical time."
    assert channel.state_values.get(
        "buf"
    ), "The episode should populate command history."

    channel.reset()

    assert channel.actuator_values == {}, "Actuator state must be cleared."
    assert channel.sensor_values == {
        "torque": None
    }, "Sensor state must return to its initial value."
    assert (
        channel.state_values == {}
    ), "Logical time and command history must both be cleared."
