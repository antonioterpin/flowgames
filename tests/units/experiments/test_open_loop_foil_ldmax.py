"""Tests for the foil's L/D search, offline (open_loop_optimization, foil_v1).

The search measures its own Latin-hypercube poses, then spends the rest
of its budget on the pose with the highest lift over drag: BEACON's model
and Thompson draw, with lift over drag as the objective instead of
novelty. It never starts from another run's measurements. It searches
the box it is given, and only the poses inside the wall that the model is
sure of. Its files go in a timestamped folder under the results, or
where ``--out`` says. These tests run it on a toy law in place of the
foil_force law, and a toy confidence, so they need no NeuralFoil.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.open_loop_optimization.foil_v1 import campaign, ldmax_offline
from experiments.open_loop_optimization.shared.solvers.beacon import (
    Admissible,
)
from flowgames.actuation.sim.kstx06plus.foil import link_tip_mm

_JOINTS = [f"joint_{i}" for i in range(1, 8)]


def _toy(params: dict[str, Any]) -> dict[str, float]:
    """A toy law: lift rises with joints 1, 6 and 7 and falls with 3."""
    a = np.array([float(params[j]) for j in _JOINTS])
    lift = 20.0 + 4.0 * (a[0] - a[2] + a[5] + a[6])
    drag = 5.0 + 0.2 * float(np.sum(a**2))
    return {"lift_mn": lift, "drag_mn": drag, "confidence": 1.0}


def _sure_of_all(*_: Any, **__: Any) -> Admissible:
    """A toy confidence: sure of every pose."""
    return lambda poses: np.ones(len(poses), dtype=bool)


def _search(
    monkeypatch: pytest.MonkeyPatch,
    *args: str,
    confident: Callable[..., Admissible] = _sure_of_all,
) -> None:
    """Run the search's command line on the toy law, small and fast."""
    monkeypatch.setattr(campaign, "offline_evaluator", lambda *_, **__: _toy)
    monkeypatch.setattr(campaign, "confident", confident)
    ldmax_offline.main(
        [*args, "--candidate-pool-size", "100", "--gp-n-iter", "10"]
    )


def _records(out: Path) -> list[dict[str, Any]]:
    """The search's trials.jsonl, in order."""
    return [
        json.loads(line)
        for line in (out / "trials.jsonl").read_text().splitlines()
    ]


def _poses(out: Path) -> np.ndarray:
    """Every pose the search measured, ``(n, 7)``."""
    return np.array([[r["params"][j] for j in _JOINTS] for r in _records(out)])


def test_the_search_measures_its_own_random_poses_then_lift_over_drag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4 random poses, then 2 for their lift over drag; the budget is 6.

    Each pose is in the box, inside the wall, and measured once.
    """
    out = tmp_path / "search"

    _search(monkeypatch, "--budget", "6", "--init-size", "4", "--out", str(out))

    modes = [r["extra"]["acquisition_mode"] for r in _records(out)]
    assert modes == ["init"] * 4 + ["lift_to_drag"] * 2, f"Got {modes}"
    poses = _poses(out)
    assert np.all(np.abs(poses) <= 5.0 + 1e-9), f"In the box: {poses}"
    assert np.all(
        np.abs(link_tip_mm(poses)[:, 1]) <= campaign.WALL_LIMIT_MM
    ), "Inside the wall"
    assert len({tuple(p) for p in poses.tolist()}) == 6, "Each pose once"


def test_the_search_reports_its_progress_and_draws_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row per pose, the random ones too: its forces and lift over drag.

    The best so far never falls and ends at the best measured; two
    figures are drawn.
    """
    out = tmp_path / "search"

    _search(monkeypatch, "--budget", "6", "--init-size", "4", "--out", str(out))

    with (out / "progress.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["pose"] for r in rows] == ["1", "2", "3", "4", "5", "6"], rows
    for row in rows:
        ratio = float(row["lift_mn"]) / max(float(row["drag_mn"]), 1.0)
        assert float(row["lift_to_drag"]) == pytest.approx(ratio), row
    best = [float(r["best_lift_to_drag"]) for r in rows]
    assert best == sorted(best), f"The best so far never falls: {best}"
    assert best[-1] == pytest.approx(
        max(float(r["lift_to_drag"]) for r in rows)
    ), f"It ends at the best measured: {best}"
    for name in ("ldmax_progress.png", "ldmax_forces.png"):
        assert (out / name).stat().st_size > 0, f"{name} must be drawn"


def test_without_out_the_files_go_under_the_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --out, the search's folder is a timestamped one."""
    monkeypatch.setattr(ldmax_offline, "RESULTS_DIR", tmp_path / "results")

    _search(monkeypatch, "--budget", "3", "--init-size", "2")

    (out,) = (tmp_path / "results").iterdir()
    assert len(_records(out)) == 3, "The search's poses are written there"


def test_the_search_never_starts_from_another_runs_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There is no --start: every search measures its own random poses."""
    with pytest.raises(SystemExit):
        _search(monkeypatch, "--start", str(tmp_path), "--budget", "2")


def test_the_search_keeps_to_the_box_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--joint-range 10: poses past 5 deg, none past 10."""
    out = tmp_path / "wide"

    _search(
        monkeypatch,
        "--budget",
        "6",
        "--init-size",
        "4",
        "--joint-range",
        "10",
        "--out",
        str(out),
    )

    poses = _poses(out)
    assert np.all(np.abs(poses) <= 10.0 + 1e-9), f"Within ±10 deg: {poses}"
    assert np.any(np.abs(poses) > 5.0), f"And past the default 5: {poses}"


@pytest.mark.parametrize(
    ("argv", "floor"),
    [([], 0.9), (["--confidence-floor", "0.95"], 0.95)],
    ids=["default", "given"],
)
def test_the_search_measures_only_the_poses_the_model_is_sure_of(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    floor: float,
) -> None:
    """The floor and the speed go to the confidence check; it is obeyed.

    The toy confidence is sure of a pose only while joint 1 is at most 0.
    """
    asked: list[tuple[float, float]] = []

    def confident(
        confidence_floor: float, *, water_speed_m_s: float
    ) -> Admissible:
        asked.append((confidence_floor, water_speed_m_s))
        return lambda poses: np.asarray(poses)[:, 0] <= 0.0

    out = tmp_path / "sure"

    _search(
        monkeypatch,
        "--budget",
        "6",
        "--init-size",
        "4",
        "--water-speed",
        "0.3",
        "--out",
        str(out),
        *argv,
        confident=confident,
    )

    assert asked == [(floor, 0.3)], f"Got {asked}"
    poses = _poses(out)
    assert len(poses) == 6, f"The budget is spent: {poses}"
    assert np.all(poses[:, 0] <= 0.0), f"Only the poses it is sure of: {poses}"
