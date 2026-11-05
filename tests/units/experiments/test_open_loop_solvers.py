"""Objective-based open-loop solvers find known single- and multi-team optima.

Exercises objective-based solvers and multi-team / bilevel optimization:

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
from unittest.mock import Mock

import optuna
import pytest

from experiments.open_loop_optimization.shared.solvers import (
    nested_optuna as nested_optuna_module,
)
from experiments.open_loop_optimization.shared.solvers._io import read_trials
from experiments.open_loop_optimization.shared.solvers.grid import (
    GridSolver,
    GridSolverConfig,
)
from experiments.open_loop_optimization.shared.solvers.grid_x_optuna import (
    GridXOptunaSolver,
    GridXOptunaSolverConfig,
)
from experiments.open_loop_optimization.shared.solvers.nested_optuna import (
    NestedOptunaSolver,
    NestedOptunaSolverConfig,
)
from experiments.open_loop_optimization.shared.solvers.optuna import (
    OptunaSolver,
    OptunaSolverConfig,
)
from tests.support.resonant import resonant_torque

pytestmark = pytest.mark.usefixtures("trial_storage")


def _nested_config(tmp_path: Any, **overrides: Any) -> NestedOptunaSolverConfig:
    """Build a minimal nested-solver config with optional test overrides.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        **overrides: Configuration values replacing the minimal defaults.

    Returns:
        A validated nested Optuna solver configuration.
    """
    values: dict[str, Any] = {
        "outer_search_space": {
            "outer_param": {"type": "int", "low": 0, "high": 0}
        },
        "inner_search_space": {
            "inner_param": {"type": "int", "low": 0, "high": 0}
        },
        "outer_team": "outer",
        "inner_team": "inner",
        "n_outer_trials": 1,
        "n_inner_trials": 1,
        "outer_direction": "maximize",
        "inner_direction": "maximize",
        "artifacts_dir": tmp_path,
        "seed": 0,
    }
    values.update(overrides)
    return NestedOptunaSolverConfig(**values)


def _nested_evaluator(params: dict[str, Any]) -> dict[str, float]:
    """Return stable scores for sampler-configuration tests.

    Args:
        params: Suggested parameters, unused by this constant objective.

    Returns:
        Scores for both configured teams.
    """
    del params
    return {"outer": 1.0, "inner": 1.0}


def _populate_nested_outer_history(
    tmp_path: Any, states: list[optuna.trial.TrialState]
) -> None:
    """Create persisted outer trials with the requested terminal states.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        states: Terminal states to append to the persisted outer study.
    """
    storage = nested_optuna_module.JournalStorage(
        nested_optuna_module.JournalFileBackend(
            str(tmp_path / "outer_journal.log")
        )
    )
    study = optuna.create_study(
        study_name=nested_optuna_module._OUTER_STUDY_NAME,
        storage=storage,
        direction="maximize",
    )
    for state in states:
        value = 1.0 if state is optuna.trial.TrialState.COMPLETE else None
        study.add_trial(optuna.trial.create_trial(state=state, value=value))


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
        read_trials(tmp_path) == result.trials
    ), "Record every completed trial"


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


def test_nested_optuna_startup_defaults(tmp_path: Any) -> None:
    """Nested TPE preserves Optuna's documented startup defaults.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
    """
    cfg = _nested_config(tmp_path)

    assert (
        cfg.outer_n_startup_trials == 10
    ), "Outer TPE must default to ten startup trials."
    assert (
        cfg.inner_n_startup_trials == 10
    ), "Inner TPE must default to ten startup trials."


def test_nested_optuna_forwards_startup_counts_to_every_sampler(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Configured startup counts reach the outer and every inner sampler.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to observe sampler construction.
    """
    sampler_calls: list[dict[str, Any]] = []
    tpe_sampler = optuna.samplers.TPESampler

    def make_sampler(**kwargs: Any) -> optuna.samplers.TPESampler:
        """Record sampler options and construct the real sampler.

        Args:
            **kwargs: Options forwarded to Optuna's sampler.

        Returns:
            A real TPE sampler configured with those options.
        """
        sampler_calls.append(kwargs)
        return tpe_sampler(**kwargs)

    monkeypatch.setattr(optuna.samplers, "TPESampler", make_sampler)
    cfg = _nested_config(
        tmp_path,
        n_outer_trials=2,
        n_inner_trials=1,
        outer_n_startup_trials=1,
        inner_n_startup_trials=0,
    )

    NestedOptunaSolver(cfg).run(_nested_evaluator)

    assert sampler_calls == [
        {"seed": 0, "n_startup_trials": 1},
        {"seed": 0, "n_startup_trials": 0},
        {"seed": 0, "n_startup_trials": 0},
    ], "The outer and both inner samplers must receive their configured counts."


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("outer_n_startup_trials", -1),
        ("inner_n_startup_trials", -1),
        ("outer_n_startup_trials", 1.5),
        ("inner_n_startup_trials", 1.5),
        ("outer_n_startup_trials", "1"),
        ("inner_n_startup_trials", "1"),
        ("outer_n_startup_trials", None),
        ("inner_n_startup_trials", None),
        ("outer_n_startup_trials", True),
        ("inner_n_startup_trials", True),
    ],
)
def test_nested_optuna_rejects_invalid_startup_counts(
    tmp_path: Any, field: str, invalid: Any
) -> None:
    """Startup counts must be non-negative, non-Boolean integers.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        field: Startup-count field under test.
        invalid: Invalid value supplied to that field.
    """
    with pytest.raises(ValueError, match=field):
        _nested_config(tmp_path, **{field: invalid})


@pytest.mark.parametrize("startup", [0, 2, 3])
def test_nested_optuna_accepts_startup_only_counts(
    tmp_path: Any, startup: int
) -> None:
    """Zero, equal, and above-total startup counts remain valid.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        startup: Accepted startup count; total trial count is two.
    """
    cfg = _nested_config(
        tmp_path,
        n_outer_trials=2,
        n_inner_trials=2,
        outer_n_startup_trials=startup,
        inner_n_startup_trials=startup,
    )

    assert (
        cfg.outer_n_startup_trials == startup
    ), "The accepted outer startup count must be preserved."
    assert (
        cfg.inner_n_startup_trials == startup
    ), "The accepted inner startup count must be preserved."


@pytest.mark.parametrize(
    ("level", "startup", "total"),
    [
        ("outer", 2, 2),
        ("outer", 3, 2),
        ("inner", 2, 2),
        ("inner", 3, 2),
    ],
)
def test_nested_optuna_warns_for_startup_only_search(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    level: str,
    startup: int,
    total: int,
) -> None:
    """Equal or above-total startup counts warn once for that level.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to observe Goggles warnings.
        level: Outer or inner startup threshold under test.
        startup: Startup threshold equal to or above the total.
        total: Total trial count for the selected level.
    """
    warning = Mock()
    monkeypatch.setattr(nested_optuna_module.logger, "warning", warning)
    overrides: dict[str, Any] = {
        "outer_n_startup_trials": 0,
        "inner_n_startup_trials": 0,
    }
    overrides[f"n_{level}_trials"] = total
    overrides[f"{level}_n_startup_trials"] = startup

    NestedOptunaSolver(_nested_config(tmp_path, **overrides)).run(
        _nested_evaluator
    )

    warning.assert_called_once()
    message = str(warning.call_args.args[0])
    assert (
        f"{level}_n_startup_trials ({startup})" in message
    ), "The warning must identify the configured startup threshold."
    assert (
        "startup/random sampling only" in message
    ), "The warning must explain that the search remains in startup."
    assert (
        "model-based TPE will not run" in message
    ), "The warning must state that model-based TPE does not run."


@pytest.mark.parametrize(
    ("states", "startup", "requested", "should_warn"),
    [
        (
            [
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.PRUNED,
            ],
            5,
            3,
            True,
        ),
        (
            [
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.COMPLETE,
                optuna.trial.TrialState.PRUNED,
            ],
            5,
            3,
            False,
        ),
        ([optuna.trial.TrialState.COMPLETE] * 5, 5, 1, False),
        ([optuna.trial.TrialState.FAIL] * 4, 5, 5, True),
        ([optuna.trial.TrialState.PRUNED] * 2, 3, 2, False),
    ],
    ids=[
        "remaining-startup-covers-invocation",
        "crosses-threshold",
        "already-past-threshold",
        "failed-trials-do-not-count",
        "pruned-trials-count",
    ],
)
def test_nested_optuna_resumed_outer_startup_warning(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    states: list[optuna.trial.TrialState],
    startup: int,
    requested: int,
    should_warn: bool,
) -> None:
    """Outer warning accounts for persisted trials using Optuna's states.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to observe Goggles warnings.
        states: Existing outer trial states in the journal-backed study.
        startup: Configured outer startup threshold.
        requested: New outer trials requested by this invocation.
        should_warn: Whether every requested trial remains in startup.
    """
    _populate_nested_outer_history(tmp_path, states)
    warning = Mock()
    monkeypatch.setattr(nested_optuna_module.logger, "warning", warning)
    cfg = _nested_config(
        tmp_path,
        n_outer_trials=requested,
        outer_n_startup_trials=startup,
        inner_n_startup_trials=0,
    )

    NestedOptunaSolver(cfg).run(_nested_evaluator)

    if should_warn:
        warning.assert_called_once()
        message = str(warning.call_args.args[0])
        assert (
            "requested outer trials" in message
        ), "The resumed-study warning must be limited to this invocation."
        assert (
            "during this invocation" in message
        ), "The warning must not make a claim about the whole persisted study."
    else:
        warning.assert_not_called()


@pytest.mark.parametrize("startup", [0, 1])
def test_nested_optuna_does_not_warn_below_total(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    startup: int,
) -> None:
    """Zero and positive below-total startup counts do not warn.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to observe Goggles warnings.
        startup: Startup threshold below the total of two trials.
    """
    warning = Mock()
    monkeypatch.setattr(nested_optuna_module.logger, "warning", warning)
    cfg = _nested_config(
        tmp_path,
        n_outer_trials=2,
        n_inner_trials=2,
        outer_n_startup_trials=startup,
        inner_n_startup_trials=startup,
    )

    NestedOptunaSolver(cfg).run(_nested_evaluator)

    warning.assert_not_called()


def test_nested_optuna_warns_once_for_all_startup_only_inner_studies(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple inner studies produce one overall startup-only warning.

    Args:
        tmp_path: pytest-provided temporary directory for solver artifacts.
        monkeypatch: pytest fixture used to observe Goggles warnings.
    """
    warning = Mock()
    monkeypatch.setattr(nested_optuna_module.logger, "warning", warning)
    cfg = _nested_config(
        tmp_path,
        n_outer_trials=3,
        n_inner_trials=1,
        outer_n_startup_trials=0,
        inner_n_startup_trials=1,
    )

    NestedOptunaSolver(cfg).run(_nested_evaluator)

    warning.assert_called_once()
    assert "every inner NestedOptuna study" in str(
        warning.call_args.args[0]
    ), "The single warning must describe all inner studies."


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
        read_trials(tmp_path) == result.trials
    ), "Record every completed trial"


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
        read_trials(tmp_path) == result.trials
    ), "Record every completed trial"
