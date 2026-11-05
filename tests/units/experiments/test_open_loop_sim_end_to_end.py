"""End-to-end: the open-loop GridSolver drives the real sim coupling.

Unlike test_open_loop_solvers (objective = the law called directly), here
each grid trial drives the actual ``ActuatorSim`` ->
``ChannelStateServer(resonant_drag_law)`` -> ``TorqueSensorSim`` chain over
``settings.CHANNEL_RPC`` -- the same push/pull RPC coupling a sim run uses. The
GridSolver searches the sine frequency and selects the resonant one, confirming
the benchmark's optimum survives the real pipeline. Slower than the
pure-function tests (a channel server per trial), so the grid is kept small.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from experiments.open_loop_optimization.shared.solvers._io import read_trials
from experiments.open_loop_optimization.shared.solvers.grid import (
    GridSolver,
    GridSolverConfig,
)
from flowgames import settings
from flowgames.actuation.actuator import ActuatorConfig
from flowgames.actuation.sim.ideal import ActuatorSim
from flowgames.sim_water_channel.laws import resonant_drag_law
from flowgames.sim_water_channel.rpc import ChannelStateServer
from flowgames.torque.sim.sinusoid import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensorConfig

pytestmark = pytest.mark.usefixtures("trial_storage")


_HZ = 30.0
_WINDOW_S = 2.0
_N = int(_WINDOW_S * _HZ) + 4
_ACTUATOR = "maxon"
_AMP = 1.0
_FREQ_KEY = "teams.motor.sine.freq_hz"
_TEAM = "team_motor"


def _measure_resonant_torque(
    freq: float,
    amp: float,
    *,
    port: int,
    monkeypatch: pytest.MonkeyPatch,
) -> float:
    """Drive a freq/amp sinusoid through the real sim coupling; return torque.

    Pushes ``u(t) = amp*sin(2*pi*freq*t)`` sample by sample through a real
    ``ActuatorSim`` into a channel server running ``resonant_drag_law``, then
    pulls the steady-state torque back through a real ``TorqueSensorSim``.

    Args:
        freq: Sine frequency in Hz of the drive signal pushed to the actuator.
        amp: Sine amplitude of the drive signal.
        port: Localhost port the channel state server binds for the RPC
            coupling.
        monkeypatch: pytest monkeypatch fixture, used to point
            ``settings.CHANNEL_RPC`` at the server.

    Returns:
        The steady-state torque read back from the sensor, or 0.0 if the
        sensor returned no measurement.
    """
    server = ChannelStateServer(
        update_state_fn=resonant_drag_law,
        sim_params={
            "actuator_key": _ACTUATOR,
            "resonant_freq_hz": 1.0,
            "update_hz": _HZ,
            "window_s": _WINDOW_S,
        },
        sensor_topics=["torque"],
        port=port,
        # The drive below applies _N commands back to back with no pacing,
        # so the law must advance once per push for the window to fill.
        # This exercises the ActuatorSim -> channel -> sensor chain, not
        # the tick.
        advance_on_push=True,
    )
    server.start()
    monkeypatch.setattr(settings, "CHANNEL_RPC", f"127.0.0.1:{server.port}")
    actuator = ActuatorSim(ActuatorConfig(name=_ACTUATOR))
    sensor = TorqueSensorSim(
        TorqueSensorConfig(name="torque", sim_config={"sin_amplitude": 0.0})
    )
    sensor.start()
    try:
        for k in range(_N):
            u = amp * np.sin(2.0 * np.pi * freq * k / _HZ)
            actuator.apply({1: float(u)})
        torque = sensor.read_measurement()
    finally:
        sensor.stop()
        actuator.stop()
        server.close()
    return float(torque) if torque is not None else 0.0


@pytest.mark.integration
def test_grid_solver_drives_real_sim_to_resonant_optimum(
    pick_free_port: Callable[[], int],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """GridSolver over the real ActuatorSim->channel->sensor picks 1 Hz.

    Args:
        pick_free_port: Fixture returning a free localhost port, one per trial.
        monkeypatch: pytest monkeypatch fixture, forwarded to the measurement.
        tmp_path: pytest-provided temporary directory for the solver artifacts.
    """

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score one grid point by driving the real sim coupling.

        Args:
            params: Trial parameters mapping ``_FREQ_KEY`` to the sine
                frequency in Hz to evaluate.

        Returns:
            A per-team score dict mapping ``_TEAM`` to the measured resonant
            torque for the trial frequency.
        """
        return {
            _TEAM: _measure_resonant_torque(
                params[_FREQ_KEY],
                _AMP,
                port=pick_free_port(),
                monkeypatch=monkeypatch,
            )
        }

    cfg = GridSolverConfig(
        params={_FREQ_KEY: [0.5, 0.9, 1.0, 2.0]},
        objective_team=_TEAM,
        artifacts_dir=tmp_path,
        direction="maximize",
    )
    result = GridSolver(cfg).run(evaluator)

    scored = {t.params[_FREQ_KEY]: t.scores[_TEAM] for t in result.trials}
    # 1 Hz wins; the near-resonant 0.9 Hz probe scores high-but-lower -- a
    # non-zero baseline (unlike the exactly-orthogonal 0.5/2 Hz harmonics) that
    # exercises the coupling and would catch a broadened/mislocated resonance.
    assert (
        scored[1.0] > scored[0.9] > 0.1
    ), f"The score must peak at resonance and stay above noise: {scored}"
    assert (
        scored[1.0] > scored[0.5]
    ), f"Resonance must beat the low tone: {scored}"
    assert (
        scored[1.0] > scored[2.0]
    ), f"Resonance must beat the high tone: {scored}"
    assert result.objective_value == pytest.approx(1.0, abs=1e-6), (
        "The solver must report the resonant optimum, got"
        f" {result.objective_value}"
    )
    assert (
        len(result.trials) == 4
    ), f"Every grid point must be recorded, got {len(result.trials)}"
    assert (
        read_trials(tmp_path) == result.trials
    ), "Record every completed trial"
