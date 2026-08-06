"""Episode reset regression tests for open-loop channel simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from flowgames.sim_water_channel.channel import SimWaterChannel
from flowgames.sim_water_channel.laws import factored_drag_law


def _uniform_clock(hz: float) -> Any:
    """A zero-arg clock returning 0, 1/hz, 2/hz, ... on successive calls.

    The law timestamps pushes on the wall clock (several actuator nodes
    push concurrently in a real run); injecting a uniform clock keeps
    these tests deterministic and fast. The tick is derived by division,
    not accumulation: accumulated float steps round the window-span
    check differently at different absolute offsets, which would make
    the two episodes warm up at different indices.
    """
    state = {"i": -1}

    def clock() -> float:
        state["i"] += 1
        return state["i"] / hz

    return clock


def _channel() -> SimWaterChannel:
    """Build the setup-v0 factored-drag channel at a compact test rate.

    The window is deliberately not a multiple of the clock tick: a
    sample landing exactly on the prune boundary is kept or dropped by
    float rounding that differs with the absolute time offset, which
    would make the two episodes' windows differ structurally. Off the
    grid, pruning is offset-independent (as it is for the irregular
    timestamps of a real run).
    """
    return SimWaterChannel(
        update_state_fn=factored_drag_law,
        sim_params={
            "actuator_key": "cylinder",
            "window_s": 0.47,
            "update_hz": 20.0,
            "f_low": 1.0,
            "f_high": 3.0,
            "clock": _uniform_clock(20.0),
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
    """Reset makes repeated setup-v0 trajectories deterministic.

    The law timestamps on the (injected) wall clock, so the second
    episode runs at a different absolute time offset; its relative
    sample grid is identical, leaving only sub-ulp rounding differences
    in the matched filter. Equality therefore holds to float precision,
    and the warm-up structure (which steps are ``None``) must match
    exactly.
    """
    channel = _channel()

    first_torque, first_reward = _episode(channel)
    channel.reset()
    second_torque, second_reward = _episode(channel)

    assert len(second_torque) == len(first_torque), (
        "Both episodes must produce one sample per step, got"
        f" {len(first_torque)} vs {len(second_torque)}"
    )
    for step, (first, second) in enumerate(zip(first_torque, second_torque)):
        assert (first is None) == (second is None), (
            "The warm-up must re-anchor identically after reset;"
            f" step {step}: {first} vs {second}"
        )
        if first is not None:
            assert second == pytest.approx(first, abs=1e-12), (
                "Identical commands after reset must produce identical"
                f" torque; step {step}: {first} vs {second}"
            )
    assert second_reward == pytest.approx(
        first_reward, abs=1e-12
    ), "Identical torque after reset must produce identical rewards."


def test_reset_clears_commands_sensors_and_history() -> None:
    """Channel reset clears both public values and factored-law internals."""
    channel = _channel()
    _episode(channel)
    assert channel.actuator_values, "The episode should populate commands."
    assert (
        channel.sensor_values["torque"] is not None
    ), "The factored-law window should produce torque before reset."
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
    ), "The warm-up origin and command history must both be cleared."
