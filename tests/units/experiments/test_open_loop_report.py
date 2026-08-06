"""The open-loop end-of-run console summary.

``summarize_result`` is what a sweep prints when it finishes: the winner
with its parameters, the ranked table over the parameters that varied,
the bilevel outer-point structure, and the failure count. These pin the
selection and orientation logic (objective team, direction), the
compaction rules (constant parameters dropped, shared prefix stripped,
row cap with a pointer to ``trials.jsonl``), and the degenerate cases,
so the console answer stays trustworthy without opening W&B.
"""

from __future__ import annotations

from pathlib import Path

from experiments.open_loop_optimization.common.report import summarize_result
from experiments.open_loop_optimization.common.solver_types import (
    SolverResult,
    Trial,
)

_DIR = Path("/tmp/artifacts")


def _grid_result() -> SolverResult:
    """Three scored grid trials over freq, one failed, constant rpm."""
    freqs_scores = [(1.0, -0.9), (2.0, 0.1), (3.0, 0.9)]
    trials = [
        Trial(
            trial_id=f"grid_{i:04d}",
            params={
                "teams.cyl.sine.freq_hz": freq,
                "teams.cyl.sine.max_rpm": 150.0,
            },
            scores={"team_cyl": score, "team_props": 0.0},
        )
        for i, (freq, score) in enumerate(freqs_scores)
    ]
    trials.append(
        Trial(
            trial_id="grid_0003",
            params={
                "teams.cyl.sine.freq_hz": 5.0,
                "teams.cyl.sine.max_rpm": 150.0,
            },
            scores={},
            extra={"status": "subprocess_failed"},
        )
    )
    return SolverResult(trials=trials, objective_value=0.9, artifacts_dir=_DIR)


def _summary(result: SolverResult, **cfg: object) -> str:
    """Render ``result`` with a grid-style solver config."""
    solver_cfg = {
        "name": "grid",
        "objective_team": "team_cyl",
        "direction": "maximize",
        **cfg,
    }
    return summarize_result(result, solver_name="grid", solver_cfg=solver_cfg)


def test_winner_line_names_trial_score_and_params() -> None:
    """The winner is answerable from the first lines alone."""
    summary = _summary(_grid_result())
    assert (
        "winner: grid_0002 | team_cyl=0.9 (maximize)" in summary
    ), f"The winner line must name trial, score, direction: {summary}"
    assert (
        "freq_hz=3" in summary.splitlines()[1]
    ), f"The winner line must carry the winning parameters: {summary}"


def test_ranking_orders_trials_along_the_direction() -> None:
    """Maximize ranks best-first; minimize reverses the order."""
    summary = _summary(_grid_result())
    lines = summary.splitlines()
    order = [ln.split("|")[0] for ln in lines if ln.startswith("  ")]
    assert (
        "grid_0002" in order[0]
    ), f"maximize must rank the highest score first, got {order}"
    assert (
        "grid_0000" in order[2]
    ), f"maximize must rank the lowest score last, got {order}"

    reversed_summary = _summary(_grid_result(), direction="minimize")
    lines = reversed_summary.splitlines()
    order = [ln.split("|")[0] for ln in lines if ln.startswith("  ")]
    assert (
        "grid_0000" in order[0]
    ), f"minimize must rank the lowest score first, got {order}"


def test_constant_params_are_dropped_and_prefix_stripped() -> None:
    """Rows show only what varied, without the shared dotted prefix."""
    summary = _summary(_grid_result())
    assert "max_rpm" not in summary, (
        f"A parameter constant across trials is noise in the table:"
        f" {summary}"
    )
    assert (
        "freq_hz=" in summary
    ), f"The varying parameter must be shown: {summary}"
    assert (
        "teams.cyl" not in summary
    ), f"The shared dotted prefix must be stripped from labels: {summary}"


def test_failures_are_counted_with_their_status() -> None:
    """Failed trials stay visible with their recorded status."""
    summary = _summary(_grid_result())
    assert "failed trials: 1 (subprocess_failed: 1) -- grid_0003" in (
        summary
    ), f"A failed trial must be counted with its status: {summary}"


def test_row_cap_points_at_the_full_list() -> None:
    """A large sweep truncates the table but says so."""
    trials = [
        Trial(
            trial_id=f"grid_{i:04d}",
            params={"teams.cyl.sine.freq_hz": float(i)},
            scores={"team_cyl": float(i)},
        )
        for i in range(20)
    ]
    result = SolverResult(
        trials=trials, objective_value=19.0, artifacts_dir=_DIR
    )
    summary = _summary(result)
    shown = [
        ln
        for ln in summary.splitlines()
        if ln.strip().startswith(tuple("123456789"))
    ]
    assert (
        "... 8 more (full list:" in summary
    ), f"Truncation must be stated, not silent: {summary}"
    assert (
        "trials.jsonl" in summary
    ), f"The truncation note must point at the full list: {summary}"
    assert len(shown) <= 12, f"The table must respect the cap: {summary}"


def test_bilevel_shows_outer_points_and_marks_the_winner() -> None:
    """Nested runs list each outer point's best inner response."""
    trials = [
        Trial(
            trial_id=f"no_o{o:04d}_i{i:04d}",
            params={
                "teams.increaser.sine.freq_hz": float(o),
                "teams.reducer.sine.freq_hz": float(i),
            },
            scores={
                "team_increaser": -1.5 + 0.1 * o,
                "team_reducer": 1.5 - 0.1 * o + 0.01 * i,
            },
            extra={"outer_trial": o},
        )
        for o in range(2)
        for i in range(2)
    ]
    result = SolverResult(
        trials=trials, objective_value=-1.4, artifacts_dir=_DIR
    )
    summary = summarize_result(
        result,
        solver_name="nested_optuna",
        solver_cfg={
            "outer_team": "team_increaser",
            "inner_team": "team_reducer",
            "outer_direction": "maximize",
            "inner_direction": "maximize",
        },
    )
    assert (
        "outer points (team_increaser maximize" in summary
    ), f"A bilevel run must show its outer structure: {summary}"
    assert (
        summary.count("best inner") == 2
    ), f"Each outer point must show its best inner response: {summary}"
    # Outer 1 gives the increaser -1.4 (> -1.5), so it wins the outer level.
    winner_lines = [
        ln for ln in summary.splitlines() if ln.endswith("<- winner")
    ]
    assert (
        len(winner_lines) == 1
    ), f"The outer winner must be marked exactly once: {summary}"
    assert (
        "outer 1:" in winner_lines[0]
    ), f"The mark must sit on the best outer point: {summary}"


def test_no_scored_trials_says_so() -> None:
    """An all-failed sweep reports plainly instead of a bogus ranking."""
    result = SolverResult(
        trials=[
            Trial(
                trial_id="grid_0000",
                params={"teams.cyl.sine.freq_hz": 1.0},
                scores={},
                extra={"status": "timeout"},
            )
        ],
        objective_value=None,
        artifacts_dir=_DIR,
    )
    summary = _summary(result)
    assert (
        "no trial returned scores" in summary
    ), f"An all-failed sweep must say so: {summary}"
    assert (
        "timeout: 1" in summary
    ), f"The failure reason must be visible: {summary}"
