"""Every registered open-loop solver finds a known optimum (incl. multi-team).

Exercises all four registered solvers and the multi-team / bilevel machinery:

- GridSolver on a single team over the resonant benchmark's (freq, amp) grid
  (objective given by ``resonant_drag_law`` directly, no per-trial subprocess).
- GridSolver with two competing teams scored per trial (optimises only the
  configured ``objective_team``).
- OptunaSolver searching the sine frequency for the resonant benchmark's 1 Hz
  optimum (single team, TPE).
- GridXOptunaSolver and NestedOptunaSolver on synthetic bilevel objectives with
  closed-form optima, verifying the outer/inner two-team search.
"""

from __future__ import annotations

from typing import Any

import optuna
import pytest

from experiments.open_loop_optimization.common.solvers import (
    nested_optuna as nested_optuna_module,
)
from experiments.open_loop_optimization.common.solvers.grid import (
    GridSolver,
    GridSolverConfig,
)
from experiments.open_loop_optimization.common.solvers.grid_x_optuna import (
    GridXOptunaSolver,
    GridXOptunaSolverConfig,
)
from experiments.open_loop_optimization.common.solvers.nested_optuna import (
    NestedOptunaSolver,
    NestedOptunaSolverConfig,
)
from experiments.open_loop_optimization.common.solvers.optuna import (
    OptunaSolver,
    OptunaSolverConfig,
)
from tests.support.resonant import resonant_torque


def test_grid_solver_optimises_only_the_objective_team(tmp_path: Any) -> None:
    """With two teams scored per trial, the grid picks objective_team's peak.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
    """

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score two competing teams for one grid point.

        Args:
            params: Trial params with key ``x``.

        Returns:
            Scores where team ``a`` peaks at ``x=1`` and team ``b`` at ``x=3``.
        """
        x = params["x"]
        return {"a": -((x - 1.0) ** 2), "b": -((x - 3.0) ** 2)}

    cfg = GridSolverConfig(
        params={"x": [0.0, 1.0, 2.0, 3.0]},
        objective_team="a",
        artifacts_dir=tmp_path,
        direction="maximize",
    )
    result = GridSolver(cfg).run(evaluator)

    best = max(result.trials, key=lambda t: t.scores["a"])
    assert (
        best.params["x"] == 1.0
    ), f"The grid must peak the objective team, not team b, got {best.params}"
    assert result.objective_value == pytest.approx(0.0), (
        "The reported value is the objective team's, got"
        f" {result.objective_value}"
    )
    assert (
        len(result.trials) == 4
    ), f"Every grid point must be recorded, got {len(result.trials)}"
    assert all({"a", "b"} <= set(t.scores) for t in result.trials), (
        "Every trial must score both teams, got"
        f" {[t.scores for t in result.trials]}"
    )


def test_optuna_solver_finds_the_resonant_optimum(tmp_path: Any) -> None:
    """OptunaSolver searches the sine frequency and converges near 1 Hz.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
    """

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score one frequency by the resonant benchmark torque.

        Args:
            params: Trial params with key ``freq_hz``.

        Returns:
            A single-team score equal to the resonant torque at that freq.
        """
        return {"motor": resonant_torque(params["freq_hz"])}

    cfg = OptunaSolverConfig(
        search_space={"freq_hz": {"type": "float", "low": 0.3, "high": 3.0}},
        objective_team="motor",
        n_trials=120,
        direction="maximize",
        artifacts_dir=tmp_path,
        seed=0,
    )
    result = OptunaSolver(cfg).run(evaluator)

    # Convergence, not sampler luck: the best trial must sit at the 1 Hz
    # resonance (off-resonance scores ~0). A meets-or-beats bound against
    # the analytic optimum would flip on any Optuna sampler change and
    # masquerade as a physics regression.
    reference = resonant_torque(1.0)
    best = max(result.trials, key=lambda t: t.scores.get("motor", -1.0))
    assert best.params["freq_hz"] == pytest.approx(1.0, abs=0.05), (
        "TPE must converge to the 1 Hz resonant frequency, best trial was "
        f"at {best.params['freq_hz']:.3f} Hz"
    )
    assert best.scores["motor"] > 0.9 * reference, (
        f"Best torque {best.scores['motor']:.3f} is not within 10% of the "
        f"nominal 1 Hz reference {reference:.3f}"
    )
    assert (
        tmp_path / "trials.jsonl"
    ).exists(), "The per-trial log must be written next to the results."


def test_grid_x_optuna_optimises_inner_team_per_cell(tmp_path: Any) -> None:
    """Per outer grid cell, the inner Optuna study maximises the inner team.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
    """

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score the fixed outer team and the optimised inner team.

        Args:
            params: Merged params with outer key ``a`` and inner key ``b``.

        Returns:
            Scores where inner team ``tb`` peaks at ``b=2`` (independent of
            the held-fixed outer ``a``).
        """
        return {"ta": params["a"], "tb": -((params["b"] - 2.0) ** 2)}

    cfg = GridXOptunaSolverConfig(
        outer_params={"a": [0.0, 1.0]},
        inner_search_space={"b": {"type": "float", "low": -5.0, "high": 5.0}},
        outer_team="ta",
        inner_team="tb",
        n_inner_trials=200,
        inner_direction="maximize",
        artifacts_dir=tmp_path,
        seed=0,
    )
    result = GridXOptunaSolver(cfg).run(evaluator)

    # Inner study reaches tb's analytic max (0, at b=2).
    assert result.objective_value == pytest.approx(0.0, abs=1e-3), (
        "The inner study must reach the inner team's optimum, got"
        f" {result.objective_value}"
    )
    # both outer cells were explored
    cells = {t.extra.get("outer_cell") for t in result.trials}
    assert cells == {
        0,
        1,
    }, f"Every outer grid cell must run its own inner study, got {cells}"


def test_nested_optuna_solves_the_bilevel_optimum(tmp_path: Any) -> None:
    """Outer maximises its own score at the inner team's best response.

    Inner score ``-(b-1)^2 + 4 - a^2`` is maximised over ``b`` at ``b=1``,
    while outer score ``4 - a^2`` is maximised over ``a`` at ``a=0`` -> 4.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
    """

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score the bilevel objective for merged outer/inner params.

        Args:
            params: Merged params with outer key ``a`` and inner key ``b``.

        Returns:
            Separate inner and outer team scores for the evaluation.
        """
        a, b = params["a"], params["b"]
        return {
            "inner": -((b - 1.0) ** 2) + 4.0 - a**2,
            "outer": 4.0 - a**2,
        }

    cfg = NestedOptunaSolverConfig(
        outer_search_space={"a": {"type": "float", "low": -5.0, "high": 5.0}},
        inner_search_space={"b": {"type": "float", "low": -5.0, "high": 5.0}},
        outer_team="outer",
        inner_team="inner",
        n_outer_trials=80,
        n_inner_trials=50,
        outer_direction="maximize",
        inner_direction="maximize",
        artifacts_dir=tmp_path,
        seed=0,
    )
    result = NestedOptunaSolver(cfg).run(evaluator)

    # Outer reaches the bilevel optimum value 4 (a=0, b=1; see docstring).
    assert result.objective_value == pytest.approx(4.0, abs=1e-3), (
        "The outer level must reach the bilevel optimum, got"
        f" {result.objective_value}"
    )
    assert (
        tmp_path / "trials.jsonl"
    ).exists(), "The per-trial log must be written next to the results."


def test_nested_optuna_uses_outer_score_at_inner_best_response(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The outer objective comes from the follower-selected evaluation.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to make parameter suggestions exact.
    """
    evaluated_candidates: list[str] = []

    def suggest(
        trial: optuna.Trial, name: str, spec: dict[str, Any]
    ) -> int | str:
        """Return one outer point and both inner candidates deterministically.

        Args:
            trial: Active Optuna trial whose number selects the candidate.
            name: Name of the parameter being suggested.
            spec: Unused distribution specification.

        Returns:
            The sole outer point or alternating inner candidate name.
        """
        del spec
        if name == "outer_param":
            return 0
        return "A" if trial.number == 0 else "B"

    monkeypatch.setattr(nested_optuna_module, "_suggest", suggest)

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Give the inner and outer teams conflicting candidate preferences.

        Args:
            params: Merged outer and inner parameters.

        Returns:
            Scores making A the inner optimum but B the outer preference.
        """
        candidate = str(params["candidate"])
        evaluated_candidates.append(candidate)
        if candidate == "A":
            return {"inner": 10.0, "outer": -7.0}
        return {"inner": 1.0, "outer": 100.0}

    cfg = NestedOptunaSolverConfig(
        outer_search_space={
            "outer_param": {"type": "int", "low": 0, "high": 0}
        },
        inner_search_space={
            "candidate": {"type": "categorical", "choices": ["A", "B"]}
        },
        outer_team="outer",
        inner_team="inner",
        n_outer_trials=1,
        n_inner_trials=2,
        outer_direction="maximize",
        inner_direction="maximize",
        artifacts_dir=tmp_path,
        seed=0,
    )

    result = NestedOptunaSolver(cfg).run(evaluator)

    assert evaluated_candidates == [
        "A",
        "B",
    ], "Both conflicting inner candidates must be evaluated."
    assert (
        result.objective_value == -7.0
    ), "The outer objective must be the outer-team score from inner choice A."


def test_nested_optuna_prunes_when_best_response_lacks_outer_score(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing outer score prunes rather than substituting the inner score.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to make parameter suggestions exact.
    """

    def suggest(trial: optuna.Trial, name: str, spec: dict[str, Any]) -> int:
        """Return the only configured outer and inner parameter values.

        Args:
            trial: Active Optuna trial, unused for single-value suggestions.
            name: Parameter name, unused for single-value suggestions.
            spec: Distribution specification, unused by this test double.

        Returns:
            The sole parameter value.
        """
        del trial, name, spec
        return 0

    monkeypatch.setattr(nested_optuna_module, "_suggest", suggest)

    cfg = NestedOptunaSolverConfig(
        outer_search_space={
            "outer_param": {"type": "int", "low": 0, "high": 0}
        },
        inner_search_space={
            "inner_param": {"type": "int", "low": 0, "high": 0}
        },
        outer_team="outer",
        inner_team="inner",
        n_outer_trials=1,
        n_inner_trials=1,
        outer_direction="maximize",
        inner_direction="maximize",
        artifacts_dir=tmp_path,
        seed=0,
    )

    result = NestedOptunaSolver(cfg).run(lambda params: {"inner": 10.0})

    assert (
        result.objective_value is None
    ), "An unavailable outer-team score must prune the owning outer trial."


def test_grid_solver_finds_the_resonant_optimum(tmp_path: Any) -> None:
    """Single-team grid over (freq, amp) selects the resonant point.

    Composes the GridSolver with an objective given by resonant_drag_law
    (torque maximized by a 1 Hz, max-amplitude sinusoid) and asserts the
    optimizer selects that grid point. Fast: the objective is the law
    evaluated directly, not a per-trial subprocess sim run.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
    """
    freq_key = "teams.motor.sine.freq_hz"
    amp_key = "teams.motor.sine.amp"

    def evaluator(params: dict[str, Any]) -> dict[str, float]:
        """Score one grid point by the resonant torque it produces.

        Args:
            params: Grid point mapping the freq and amp keys to candidate
                sinusoid values.

        Returns:
            A mapping from the objective team to its resonant torque score.
        """
        return {
            "team_motor": resonant_torque(params[freq_key], params[amp_key])
        }

    cfg = GridSolverConfig(
        params={
            freq_key: [0.0, 0.5, 1.0, 2.0, 3.0],
            amp_key: [0.5, 1.0],
        },
        objective_team="team_motor",
        artifacts_dir=tmp_path,
        direction="maximize",
    )
    result = GridSolver(cfg).run(evaluator)

    best = max(result.trials, key=lambda t: t.scores["team_motor"])
    assert (
        best.params[freq_key] == 1.0
    ), f"The grid must select the resonant frequency, got {best.params}"
    assert (
        best.params[amp_key] == 1.0
    ), f"The grid must select the maximum amplitude, got {best.params}"
    assert result.objective_value == pytest.approx(1.0), (
        "The resonant point scores the full objective, got"
        f" {result.objective_value}"
    )
    # All 10 grid points were enumerated and logged.
    assert (
        len(result.trials) == 10
    ), f"Every grid point must be recorded, got {len(result.trials)}"
    assert (
        tmp_path / "trials.jsonl"
    ).exists(), "The per-trial log must be written next to the results."
