"""Tests for the foil's L/D search, offline (open_loop_optimization, foil_v1).

The search starts from a BEACON run's measurements and spends its budget
on the pose with the highest lift over drag: BEACON's model and Thompson
draw, with lift over drag as the objective instead of novelty. Its files
go in the BEACON run's ``ldmax/<timestamp>/`` folder. It searches the box
it is given, and only the poses inside the wall that the model is sure
of. These tests run it on a toy law in place of the foil_force law, and
a toy confidence, so they need no NeuralFoil.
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
from experiments.open_loop_optimization.shared.boundary import (
    write_boundary_report,
)
from experiments.open_loop_optimization.shared.solvers.base import Trial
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


def _start(tmp_path: Path) -> Path:
    """A BEACON run's folder: 12 poses near neutral and their boundary."""
    run = tmp_path / "beacon_run"
    rng = np.random.default_rng(0)
    trials = []
    for i in range(12):
        pose = np.round(rng.uniform(-1.0, 1.0, 7) / 0.2) * 0.2
        params = {j: float(a) for j, a in zip(_JOINTS, pose, strict=True)}
        trials.append(
            Trial(
                trial_id=f"beacon_{i:04d}",
                params=params,
                scores=_toy(params),
                extra={"acquisition_mode": "init"},
            )
        )
    run.mkdir()
    (run / "trials.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "trial_id": t.trial_id,
                    "params": t.params,
                    "scores": t.scores,
                    "extra": t.extra,
                }
            )
            + "\n"
            for t in trials
        )
    )
    write_boundary_report(
        trials=trials, outputs=list(campaign.OUTPUTS), out_dir=run, start_size=5
    )
    return run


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


def test_the_search_spends_its_budget_on_lift_over_drag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """4 new poses, each picked for its sampled lift over drag.

    Each pose is in the box, inside the wall and new: none of the BEACON
    run's is measured again. The files go in the run's ldmax/ folder.
    """
    start = _start(tmp_path)

    _search(monkeypatch, "--start", str(start), "--budget", "4")

    (out,) = (start / "ldmax").iterdir()
    records = [
        json.loads(line)
        for line in (out / "trials.jsonl").read_text().splitlines()
    ]
    assert len(records) == 4, f"The search spends its 4, got {records}"
    assert all(
        r["extra"]["acquisition_mode"] == "lift_to_drag" for r in records
    ), f"Every pose is picked for its lift over drag: {records}"
    poses = np.array([[r["params"][j] for j in _JOINTS] for r in records])
    assert np.all(np.abs(poses) <= 5.0 + 1e-9), f"In the box: {poses}"
    assert np.all(
        np.abs(link_tip_mm(poses)[:, 1]) <= campaign.WALL_LIMIT_MM
    ), "Inside the wall"
    old = {
        tuple(t.params[j] for j in _JOINTS) for t in campaign.read_trials(start)
    }
    assert not old & {
        tuple(p) for p in poses.tolist()
    }, "No BEACON pose is measured again"


def test_the_search_reports_its_progress_and_draws_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One row per new pose: its forces, its L/D and the best so far.

    The best so far counts the BEACON run's poses too, so it never falls
    below the start's best; two figures are drawn.
    """
    start = _start(tmp_path)
    start_best = max(
        t.scores["lift_mn"] / max(t.scores["drag_mn"], 1.0)
        for t in campaign.read_trials(start)
    )

    _search(monkeypatch, "--start", str(start), "--budget", "4")

    (out,) = (start / "ldmax").iterdir()
    with (out / "progress.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["pose"] for r in rows] == ["1", "2", "3", "4"], rows
    best = [float(r["best_lift_to_drag"]) for r in rows]
    assert best == sorted(best), f"The best so far never falls: {best}"
    assert best[0] >= start_best - 1e-9, f"It starts at the run's best: {best}"
    for row in rows:
        ratio = float(row["lift_mn"]) / max(float(row["drag_mn"]), 1.0)
        assert float(row["lift_to_drag"]) == pytest.approx(ratio), row
    for name in ("ldmax_progress.png", "ldmax_boundary.png"):
        assert (out / name).stat().st_size > 0, f"{name} must be drawn"


def test_the_search_writes_where_it_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--out names the folder instead of the run's ldmax/<timestamp>."""
    start = _start(tmp_path)
    out = tmp_path / "elsewhere"

    _search(
        monkeypatch, "--start", str(start), "--budget", "2", "--out", str(out)
    )

    assert (
        len((out / "trials.jsonl").read_text().splitlines()) == 2
    ), "The search's trials are written there"
    assert not (start / "ldmax").exists(), "And not in the run's folder"


def test_a_start_without_trials_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a BEACON run: there is nothing to start from."""
    with pytest.raises(ValueError, match=r"trials\.jsonl"):
        _search(monkeypatch, "--start", str(tmp_path), "--budget", "2")


def test_the_search_keeps_to_the_box_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--joint-range 10: poses past 5 deg, none past 10.

    The box's ends are among the candidates, so the search reaches past
    the default 5 deg within a few poses.
    """
    start = _start(tmp_path)
    out = tmp_path / "wide"

    _search(
        monkeypatch,
        "--start",
        str(start),
        "--budget",
        "6",
        "--joint-range",
        "10",
        "--out",
        str(out),
    )

    poses = np.array(
        [
            [json.loads(line)["params"][j] for j in _JOINTS]
            for line in (out / "trials.jsonl").read_text().splitlines()
        ]
    )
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

    start = _start(tmp_path)
    out = tmp_path / "sure"

    _search(
        monkeypatch,
        "--start",
        str(start),
        "--budget",
        "6",
        "--water-speed",
        "0.3",
        "--out",
        str(out),
        *argv,
        confident=confident,
    )

    assert asked == [(floor, 0.3)], f"Got {asked}"
    poses = np.array(
        [
            [json.loads(line)["params"][j] for j in _JOINTS]
            for line in (out / "trials.jsonl").read_text().splitlines()
        ]
    )
    assert len(poses) == 6, f"The budget is spent: {poses}"
    assert np.all(poses[:, 0] <= 0.0), f"Only the poses it is sure of: {poses}"
