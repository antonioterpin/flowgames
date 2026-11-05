"""End-to-end: the setup_v1 sim chain carries the wake-coupled optimum.

Drives the real ``ActuatorSimMyActuator`` ->
``ChannelStateServer(wake_coupled_drag_law)`` -> ``TorqueSensorSim`` chain
over ``settings.CHANNEL_RPC`` -- the coupling a v1 sim trial uses. Two
cylinder teams and a propeller team command disjoint id subsets of the one
motors node, exactly as the v1 agents do, so the test also exercises the
full-state payload (a subset push must not erase the other teams' motors).
The asserted value is the law's closed form, not scraped from a run.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest

from flowgames import settings
from flowgames.actuation.myactuator.config import ActuatorConfigMyActuator
from flowgames.actuation.myactuator.sim import ActuatorSimMyActuator
from flowgames.sim_water_channel.rpc import ChannelStateServer
from flowgames.sim_water_channel.wake_coupled import wake_coupled_drag_law
from flowgames.torque.gsv3.sim.sensor import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensorConfig

_HZ = 30.0
_WINDOW_S = 2.0
_SIGMA = 0.5
_PUSHES_PER_STEP = 3  # cylinder team 1, cylinder team 2, propeller team


def _pushing_clock() -> Callable[[], float]:
    """A clock advancing one push interval per call, starting at 0."""
    state = {"t": -1.0 / (_HZ * _PUSHES_PER_STEP)}

    def clock() -> float:
        state["t"] += 1.0 / (_HZ * _PUSHES_PER_STEP)
        return state["t"]

    return clock


def test_subset_pushes_recover_the_upstream_advantage(
    pick_free_port: Callable[[], int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """1v1 through the real RPC chain publishes the closed-form +sigma.

    Cylinder 1 (upstream) drives full speed at ``f_low`` to maximize the
    torque; cylinder 2 (downstream) full speed at ``f_high`` to minimize
    it; the propellers hold their neutral level. The law's equilibrium
    value is ``+sigma`` published, i.e. ``-sigma`` at the sensor (the
    downstream ``ScaleFilter`` of -1 flips the sign).
    """
    server = ChannelStateServer(
        update_state_fn=wake_coupled_drag_law,
        sim_params={
            "actuator_key": "motors",
            "cylinder_ids": [1, 2],
            "propeller_ids": [19],
            "window_s": _WINDOW_S,
            "rpm_ref": 150.0,
            "wake_shielding": _SIGMA,
            "f_low": 1.0,
            "f_high": 3.0,
            "prop_rpm_ref": 800.0,
            "freq_shift_gain": 2.0,
            "freq_shift_neutral": 0.5,
            "clock": _pushing_clock(),
        },
        sensor_topics=["torque"],
        port=pick_free_port(),
        # The injected clock advances once per law call, so the closed
        # form only holds with exactly one call per push.
        advance_on_push=True,
    )
    server.start()
    monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")

    actuator = ActuatorSimMyActuator(
        ActuatorConfigMyActuator(
            name="motors",
            actuator_model="MyActuator",
            motor_ids=(1, 2, 19),
            max_actuation_speed=(150.0, 150.0, 800.0),
        )
    )
    sensor = TorqueSensorSim(
        TorqueSensorConfig(name="torque", sim_config={"sin_amplitude": 0.0})
    )
    sensor.start()
    try:
        for step in range(int(_WINDOW_S * _HZ) + 5):
            t = step / _HZ
            # Each team pushes its own subset, as the v1 agents do.
            actuator.apply({1: math.sin(2.0 * math.pi * 1.0 * t)})
            actuator.apply({2: math.sin(2.0 * math.pi * 3.0 * t)})
            actuator.apply({19: 0.5})
        torque = sensor.read_measurement()
        assert torque is not None, "The chain must produce a torque reading."
        assert float(torque) == pytest.approx(-_SIGMA, abs=0.05), (
            "The sensor must read the pre-compensated upstream advantage"
            f" (-sigma), got {torque}"
        )

        # The per-episode reset restores the pre-command state: the sensor
        # clears its held torque and the law re-warms from an empty window.
        sensor.reset_episode()
        assert sensor.read_measurement() == pytest.approx(0.0, abs=1e-9), (
            "After reset_episode the sensor must read 0 until the law has"
            " re-warmed."
        )
    finally:
        sensor.stop()
        actuator.stop()
        server.close()
