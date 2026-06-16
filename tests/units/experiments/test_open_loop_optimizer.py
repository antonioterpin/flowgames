"""The open-loop GridSolver finds the known optimum of the resonant benchmark.

Composes the GridSolver with an objective given by resonant_drag_law
(torque maximized by a 1 Hz, max-amplitude sinusoid) and asserts the optimizer
selects that grid point. Fast: the objective is the law evaluated directly, not
a per-trial subprocess sim run -- so this isolates the solver + benchmark from
the heavy pipeline (which a run_explicitly end-to-end test would cover).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from experiments.common.open_loop_optimization.solvers.grid import (
    GridSolver,
    GridSolverConfig,
)
from flowgames.sim_water_channel.laws import resonant_drag_law

_HZ = 30.0
_PARAMS = {"resonant_freq_hz": 1.0, "update_hz": _HZ, "window_s": 2.0}
_N = int(2.0 * _HZ) * 2
_FREQ_KEY = "teams.motor.sine.freq_hz"
_AMP_KEY = "teams.motor.sine.amp"


def _resonant_torque(freq: float, amp: float) -> float:
    """Steady-state torque the resonant law yields for a freq/amp sinusoid.

    Args:
        freq: Sinusoid frequency in Hz driving the cylinder command.
        amp: Sinusoid amplitude scaling the cylinder command.

    Returns:
        The last non-None torque from the law after settling over the
        evaluation window.
    """
    state: dict = {}
    last = 0.0
    for k in range(_N):
        u = amp * np.sin(2.0 * np.pi * freq * k / _HZ)
        sensors, state = resonant_drag_law(
            _PARAMS, {"cylinder": [float(u)]}, {}, state
        )
        if sensors["torque"] is not None:
            last = float(sensors["torque"])
    return last


def test_grid_solver_finds_the_resonant_optimum(tmp_path: Any) -> None:
    """Maximizing torque over the grid selects (freq=1 Hz, amp=max).

    Args:
        tmp_path: pytest-provided temporary directory used as the solver
            artifacts dir.
    """

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score one grid point by the resonant torque it produces.

        Args:
            params: Grid point mapping the freq and amp keys to candidate
                sinusoid values.

        Returns:
            A mapping from the objective team to its resonant torque score.
        """
        return {
            "team_motor": _resonant_torque(params[_FREQ_KEY], params[_AMP_KEY])
        }

    cfg = GridSolverConfig(
        params={
            _FREQ_KEY: [0.0, 0.5, 1.0, 2.0, 3.0],
            _AMP_KEY: [0.5, 1.0],
        },
        objective_team="team_motor",
        artifacts_dir=tmp_path,
        direction="maximize",
    )
    result = GridSolver(cfg).run(evaluator)

    best = max(result.trials, key=lambda t: t.scores["team_motor"])
    assert best.params[_FREQ_KEY] == 1.0
    assert best.params[_AMP_KEY] == 1.0
    assert result.objective_value == pytest.approx(1.0, abs=1e-9)
    # All 10 grid points were enumerated and logged.
    assert len(result.trials) == 10
    assert (tmp_path / "trials.jsonl").exists()
