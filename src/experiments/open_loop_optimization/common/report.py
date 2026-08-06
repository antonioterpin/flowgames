"""End-of-run console summary for the open-loop optimization solvers.

``run_solver`` used to end with a single ``objective_value=...`` line, so
reading a sweep's outcome -- who won, at which parameters, how the other
points scored -- meant opening W&B or ``trials.jsonl``. This module
renders that answer on the console: a ranked table of the evaluated
points over the parameters that actually varied, the winner with its
parameters, the per-outer-point best responses for the bilevel solvers,
and the failure count. Everything is derived from the
:class:`SolverResult` the solver already returns plus the solver config
block, so the summary stays truthful for every solver without any
per-solver reporting code path.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from experiments.open_loop_optimization.common.solver_types import (
    SolverResult,
    Trial,
)

__all__ = ["summarize_result"]

# Rows shown in the ranked table; the rest is summarized with a pointer
# to trials.jsonl so a large sweep cannot flood the terminal while the
# truncation stays visible.
_MAX_ROWS = 12


def _strip_common_prefix(keys: list[str]) -> dict[str, str]:
    """Map each dotted key to a short label without the shared prefix.

    Args:
        keys: Dotted parameter paths (e.g. ``teams.cyl.sine.freq_hz``).

    Returns:
        Mapping of key to its label with the longest common leading
        dotted segments removed (the full key when nothing is shared or
        only one key exists).
    """
    if len(keys) < 2:
        return {k: k for k in keys}
    split = [k.split(".") for k in keys]
    shared = 0
    for parts in zip(*split):
        if len(set(parts)) == 1:
            shared += 1
        else:
            break
    # Keep at least the last segment even for identical keys.
    shared = min(shared, min(len(s) for s in split) - 1)
    return {k: ".".join(s[shared:]) for k, s in zip(keys, split)}


def _fmt(value: Any) -> str:
    """Render one parameter or score value compactly.

    Args:
        value: Parameter or score value.

    Returns:
        ``g``-formatted text for floats, ``str`` otherwise.
    """
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _varying_params(trials: list[Trial]) -> list[str]:
    """Return the parameter keys that take more than one value.

    Args:
        trials: Evaluated trials whose ``params`` are compared.

    Returns:
        Sorted keys with at least two distinct values across the trials;
        all keys when every parameter is constant (a single-point run
        still shows what was run).
    """
    values: dict[str, set[str]] = {}
    for trial in trials:
        for key, value in trial.params.items():
            values.setdefault(key, set()).add(repr(value))
    varying = sorted(k for k, seen in values.items() if len(seen) > 1)
    if varying:
        return varying
    return sorted(values)


def _trial_labels(trials: list[Trial]) -> dict[str, str]:
    """Short labels for the parameters worth showing per trial.

    Only parameters that vary across the trials are shown, labeled with
    the prefix shared by **all** parameter keys stripped -- so a sweep
    over ``teams.cyl.sine.freq_hz`` with a constant
    ``teams.cyl.sine.max_rpm`` renders as ``freq_hz``.

    Args:
        trials: Evaluated trials whose parameters are labeled.

    Returns:
        Mapping of each varying parameter key to its short label.
    """
    all_keys = sorted({key for t in trials for key in t.params})
    labels = _strip_common_prefix(all_keys)
    return {key: labels[key] for key in _varying_params(trials)}


def _params_label(trial: Trial, labels: dict[str, str]) -> str:
    """Render a trial's varying parameters as ``label=value`` pairs.

    Args:
        trial: Trial whose parameters are rendered.
        labels: Keys to render, mapped to their short labels.

    Returns:
        Space-joined ``label=value`` pairs, in label order.
    """
    return " ".join(
        f"{label}={_fmt(trial.params[key])}"
        for key, label in labels.items()
        if key in trial.params
    )


def _scores_label(trial: Trial, teams: list[str]) -> str:
    """Render a trial's per-team scores in a stable team order.

    Args:
        trial: Trial whose scores are rendered.
        teams: Team names to render, in output order.

    Returns:
        Space-joined ``team=score`` pairs (teams missing from the trial
        are skipped).
    """
    return " ".join(
        f"{team}={_fmt(trial.scores[team])}"
        for team in teams
        if team in trial.scores
    )


def _ranked(
    trials: list[Trial], objective_team: str | None, direction: str
) -> list[Trial]:
    """Order scored trials best-first along the objective.

    Args:
        trials: Scored trials to rank.
        objective_team: Team whose score is the objective, or ``None``
            to keep the evaluation order.
        direction: ``"maximize"`` or ``"minimize"``.

    Returns:
        The trials ranked by the objective team's score (trials without
        that score sink to the end), or in evaluation order when no
        objective team applies.
    """
    if objective_team is None:
        return list(trials)
    sign = -1.0 if direction == "maximize" else 1.0

    def key(trial: Trial) -> tuple[int, float]:
        score = trial.scores.get(objective_team)
        if score is None:
            return 1, 0.0
        return 0, sign * float(score)

    return sorted(trials, key=key)


def _failure_line(failed: list[Trial]) -> list[str]:
    """Summarize failed trials by their recorded status.

    Args:
        failed: Trials that produced no scores.

    Returns:
        Lines listing the failure count by status (empty when none
        failed), so a sweep with silent losses cannot read as complete.
    """
    if not failed:
        return []
    reasons = Counter(str(t.extra.get("status", "no scores")) for t in failed)
    detail = ", ".join(f"{status}: {n}" for status, n in reasons.items())
    ids = ", ".join(t.trial_id for t in failed[:6])
    more = "" if len(failed) <= 6 else f", +{len(failed) - 6} more"
    return [
        f"failed trials: {len(failed)} ({detail}) -- {ids}{more}",
    ]


def _bilevel_lines(
    trials: list[Trial], solver_cfg: dict[str, Any], teams: list[str]
) -> list[str]:
    """Render the outer-point structure of a bilevel run.

    Groups the inner trials by their recorded outer point
    (``extra.outer_trial`` or ``extra.outer_cell``), shows each outer
    point's best inner response along the inner objective, and marks the
    outer winner along the outer objective.

    Args:
        trials: All scored trials of the bilevel run.
        solver_cfg: Solver config block with ``outer_team``,
            ``inner_team`` and their directions.
        teams: Team names, in output order.

    Returns:
        Lines describing each outer point (empty when the trials carry
        no outer grouping).
    """
    inner_team = str(solver_cfg["inner_team"])
    outer_team = str(solver_cfg["outer_team"])
    inner_direction = str(solver_cfg.get("inner_direction", "maximize"))
    outer_direction = str(solver_cfg.get("outer_direction", "maximize"))

    groups: dict[Any, list[Trial]] = {}
    for trial in trials:
        outer = trial.extra.get("outer_trial", trial.extra.get("outer_cell"))
        if outer is None:
            return []
        groups.setdefault(outer, []).append(trial)

    best_by_group: dict[Any, Trial] = {}
    for outer, group in groups.items():
        ranked = _ranked(group, inner_team, inner_direction)
        best_by_group[outer] = ranked[0]

    outer_sign = -1.0 if outer_direction == "maximize" else 1.0
    winner = min(
        best_by_group,
        key=lambda o: outer_sign
        * float(best_by_group[o].scores.get(outer_team, 0.0)),
    )

    labels = _trial_labels(trials)
    lines = [
        f"outer points ({outer_team} {outer_direction}, inner best"
        f" response by {inner_team} {inner_direction}):"
    ]
    for outer in sorted(groups, key=str):
        best = best_by_group[outer]
        mark = " <- winner" if outer == winner else ""
        lines.append(
            f"  outer {outer}: best inner {best.trial_id} |"
            f" {_params_label(best, labels)} |"
            f" {_scores_label(best, teams)}{mark}"
        )
    return lines


def summarize_result(
    result: SolverResult,
    *,
    solver_name: str,
    solver_cfg: dict[str, Any],
    max_rows: int = _MAX_ROWS,
) -> str:
    """Render a solver run as a human-readable console summary.

    Args:
        result: The solver's evaluated trials and artifacts directory.
        solver_name: Registry name of the solver that ran.
        solver_cfg: The resolved solver config block; ``objective_team``
            and ``direction`` (or the bilevel ``outer_*``/``inner_*``
            fields) select and orient the ranking.
        max_rows: Cap on ranked rows shown; the remainder is summarized.

    Returns:
        The multi-line summary text, ending with the artifacts pointer.
    """
    scored = [t for t in result.trials if t.scores]
    failed = [t for t in result.trials if not t.scores]

    is_bilevel = "outer_team" in solver_cfg and "inner_team" in solver_cfg
    if is_bilevel:
        objective_team = str(solver_cfg["inner_team"])
        direction = str(solver_cfg.get("inner_direction", "maximize"))
    else:
        objective_team_cfg = solver_cfg.get("objective_team")
        objective_team = (
            str(objective_team_cfg) if objective_team_cfg is not None else None
        )
        direction = str(solver_cfg.get("direction", "maximize"))

    lines = [
        f"[run] solver done: solver={solver_name} |"
        f" {len(result.trials)} trials ({len(scored)} scored,"
        f" {len(failed)} failed) |"
        f" objective_value={result.objective_value}"
    ]

    if not scored:
        lines.append("no trial returned scores; nothing to rank.")
        lines.extend(_failure_line(failed))
        lines.append(f"artifacts: {result.artifacts_dir}")
        return "\n".join(lines)

    teams = sorted({team for t in scored for team in t.scores})
    labels = _trial_labels(scored)
    ranked = _ranked(scored, objective_team, direction)

    winner = ranked[0]
    if objective_team is not None and objective_team in winner.scores:
        lines.append(
            f"winner: {winner.trial_id} |"
            f" {objective_team}={_fmt(winner.scores[objective_team])}"
            f" ({direction}) | {_params_label(winner, labels)}"
        )

    header = "ranked by " + (
        f"{objective_team} ({direction})"
        if objective_team is not None
        else "evaluation order"
    )
    lines.append(f"{header}:")
    for rank, trial in enumerate(ranked[:max_rows], start=1):
        lines.append(
            f"  {rank:>3}. {trial.trial_id} |"
            f" {_params_label(trial, labels)} |"
            f" {_scores_label(trial, teams)}"
        )
    if len(ranked) > max_rows:
        lines.append(
            f"  ... {len(ranked) - max_rows} more (full list:"
            f" {result.artifacts_dir / 'trials.jsonl'})"
        )

    if is_bilevel:
        lines.extend(_bilevel_lines(scored, solver_cfg, teams))

    lines.extend(_failure_line(failed))
    lines.append(f"artifacts: {result.artifacts_dir}")
    return "\n".join(lines)
