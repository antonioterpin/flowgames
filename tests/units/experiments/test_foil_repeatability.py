"""Tests for the foil's L/D-max repeatability test (foil_control, setup_v1).

The test takes the pose with the highest lift over drag from a BEACON
run's ``trials.jsonl`` and measures it again and again. These tests pin
how the pose is picked, how each trial's readings are summed up, the 1
sigma ellipse of a trial's readings, and the report written into the
BEACON run's ``repeatability/<test>/`` folder: the raw readings, the
per-trial summary, ``test.json`` and the two figures, the boundary drawn
as an outline only, without BEACON's points.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from experiments.foil_control.setup_v1 import repeatability

_JOINTS = [f"joint_{i}" for i in range(1, 8)]


def _trial(
    trial_id: str, pose: list[float], lift: float, drag: float
) -> dict[str, Any]:
    """One BEACON trial, as ``trials.jsonl`` holds it."""
    return {
        "trial_id": trial_id,
        "params": dict(zip(_JOINTS, pose, strict=True)),
        "scores": {
            "lift_mn": lift,
            "drag_mn": drag,
            "lift_std_mn": 1.0,
            "drag_std_mn": 1.0,
        },
        "extra": {"acquisition_mode": "init"},
    }


def _beacon_run(
    tmp_path: Path,
    trials: list[dict[str, Any]],
    boundary: list[tuple[float, float]] | None = None,
) -> Path:
    """A BEACON run's folder: its trials and, optionally, its boundary.

    Args:
        tmp_path: Where the folder is made.
        trials: The trials, in order.
        boundary: The boundary's ``(lift, drag)`` points in loop order.
    """
    run = tmp_path / "beacon_run"
    run.mkdir()
    (run / "trials.jsonl").write_text(
        "".join(json.dumps(t) + "\n" for t in trials)
    )
    if boundary is not None:
        with (run / "boundary.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["boundary_order", "trial_id", "lift_mn", "drag_mn", *_JOINTS]
            )
            for order, (lift, drag) in enumerate(boundary):
                writer.writerow([order, f"b{order}", lift, drag, *[0.0] * 7])
    return run


_POSE = [1.0, -2.0, 3.0, -4.0, 5.0, -1.5, 0.5]
_TRIALS = [
    _trial("beacon_0000", [0.0] * 7, 10.0, 20.0),  # L/D 0.5
    _trial("beacon_0001", _POSE, 60.0, 12.0),  # L/D 5.0
    _trial("beacon_0002", [2.0] * 7, float("nan"), 5.0),  # not measured
    _trial("beacon_0003", [-1.0] * 7, 3.0, 0.2),  # floored: 3 / 1 = 3.0
]
_BOUNDARY = [(10.0, 20.0), (60.0, 12.0), (3.0, 0.2), (-5.0, 15.0)]


def _windows() -> list[np.ndarray]:
    """Two trials' readings, the second with one the load cell lost (NaN).

    Rows of (time since the window opened, lift, drag).
    """
    first = np.array(
        [[0.00, 58.0, 11.0], [0.01, 60.0, 12.0], [0.02, 62.0, 13.0]]
    )
    second = np.array(
        [
            [0.00, 59.0, 12.5],
            [0.01, float("nan"), float("nan")],
            [0.02, 61.0, 11.5],
            [0.03, 60.0, 12.0],
        ]
    )
    return [first, second]


def _test_info(beacon_run: Path) -> dict[str, Any]:
    """What ``test.json`` records about a test."""
    return {
        "beacon_run": str(beacon_run),
        "ldmax": repeatability.ldmax_pose(beacon_run).as_dict(),
        "rpm": 300.0,
        "trials": 2,
        "settle_s": 5.0,
        "window_s": 10.0,
        "neutral_s": 5.0,
        "run_dir": "results/experiments/foil_control/2026-10-28_15-40-12",
    }


# --------------------------------------------------------------------- #
# The pose
# --------------------------------------------------------------------- #
def test_the_pose_is_beacons_trial_with_the_highest_lift_over_drag(
    tmp_path: Path,
) -> None:
    """Lift over drag as the reward computes it: drag floored at 1 mN.

    A trial the load cell could not measure (NaN) is skipped, and a drag
    below 1 mN does not make a trial look better than it is.
    """
    pose = repeatability.ldmax_pose(_beacon_run(tmp_path, _TRIALS))

    assert pose.trial_id == "beacon_0001", f"Expected beacon_0001, got {pose}"
    assert pose.pose_deg == tuple(_POSE), f"Joint 1 first, got {pose.pose_deg}"
    assert (pose.lift_mn, pose.drag_mn) == (60.0, 12.0), f"Got {pose}"
    assert pose.lift_to_drag == pytest.approx(5.0), f"Got {pose}"


def test_a_folder_without_trials_is_refused(tmp_path: Path) -> None:
    """Not a BEACON run, or one that measured nothing: no pose to repeat."""
    with pytest.raises(ValueError, match=r"trials\.jsonl"):
        repeatability.ldmax_pose(tmp_path)

    unmeasured = [_trial("beacon_0000", _POSE, float("nan"), 3.0)]
    with pytest.raises(ValueError, match="measured"):
        repeatability.ldmax_pose(_beacon_run(tmp_path, unmeasured))


# --------------------------------------------------------------------- #
# A trial
# --------------------------------------------------------------------- #
def test_a_trial_is_summed_up_from_every_good_reading() -> None:
    """Means and spreads of lift, drag and each reading's lift over drag.

    A reading the load cell lost (NaN) is left out; the spread is the
    readings' own (population) standard deviation, as BEACON's.
    """
    rows = np.array(
        [
            [0.00, 10.0, 2.0],
            [0.01, float("nan"), float("nan")],
            [0.02, 20.0, 4.0],
            [0.03, 3.0, 0.5],  # drag floored: L/D 3
        ]
    )

    summary = repeatability.trial_summary(rows)

    lift, drag, ld = [10.0, 20.0, 3.0], [2.0, 4.0, 0.5], [5.0, 5.0, 3.0]
    expected = {
        "n_readings": 3,
        "lift_mn": np.mean(lift),
        "lift_std_mn": np.std(lift),
        "drag_mn": np.mean(drag),
        "drag_std_mn": np.std(drag),
        "lift_to_drag": np.mean(ld),
        "lift_to_drag_std": np.std(ld),
    }
    assert summary == pytest.approx(expected), f"Got {summary}"


def test_the_std_ellipse_spans_one_sigma_along_its_axes() -> None:
    """Spread 0.5 across and 2 up: axes 2*sqrt(0.5) and 2*sqrt(2), upright."""
    points = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 2.0], [0.0, -2.0]])

    width, height, angle = repeatability.std_ellipse(points)

    assert width == pytest.approx(2 * math.sqrt(2.0)), f"Got {width}"
    assert height == pytest.approx(2 * math.sqrt(0.5)), f"Got {height}"
    assert angle % 180 == pytest.approx(90.0), f"The long axis is up: {angle}"


# --------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------- #
def test_the_report_writes_the_readings_the_summary_and_the_test(
    tmp_path: Path,
) -> None:
    """Every reading of every trial, one summary row per trial, test.json."""
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    out = beacon_run / "repeatability" / "2026-10-28_15-40-12"

    repeatability.write_report(out, _windows(), _test_info(beacon_run))

    with (out / repeatability.RAW_CSV).open() as f:
        raw = list(csv.DictReader(f))
    assert [(r["trial"], r["time_s"]) for r in raw] == [
        ("1", "0.0"),
        ("1", "0.01"),
        ("1", "0.02"),
        ("2", "0.0"),
        ("2", "0.01"),
        ("2", "0.02"),
        ("2", "0.03"),
    ], f"Every reading, trial by trial, NaN kept: {raw}"
    assert set(raw[0]) == {"trial", "time_s", "lift_mn", "drag_mn"}, raw[0]

    with (out / repeatability.SUMMARY_CSV).open() as f:
        summary = list(csv.DictReader(f))
    assert [s["trial"] for s in summary] == ["1", "2"], summary
    assert summary[1]["n_readings"] == "3", "The lost reading is left out"
    assert float(summary[0]["lift_to_drag"]) == pytest.approx(
        np.mean([58 / 11, 60 / 12, 62 / 13])
    ), summary[0]
    assert set(summary[0]) == {
        "trial",
        "n_readings",
        "lift_mn",
        "lift_std_mn",
        "drag_mn",
        "drag_std_mn",
        "lift_to_drag",
        "lift_to_drag_std",
    }, summary[0]

    test = json.loads((out / repeatability.TEST_JSON).read_text())
    assert test == _test_info(beacon_run), f"test.json as given, got {test}"
    for name in (repeatability.FORCES_PNG, repeatability.LD_PNG):
        assert (out / name).stat().st_size > 0, f"{name} must be drawn"


def test_the_forces_figure_outlines_beacons_boundary_without_its_points(
    tmp_path: Path,
) -> None:
    """Drag across, lift up: the boundary as a closed line, no cloud.

    Each trial is a point at its means with a translucent 1 sigma
    ellipse, and BEACON's own measurement of the pose is marked.
    """
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    ldmax = repeatability.ldmax_pose(beacon_run)

    figure = repeatability.forces_figure(
        repeatability.read_boundary(beacon_run), _windows(), ldmax
    )

    (axes,) = figure.axes
    lines = {line.get_label(): line for line in axes.lines}
    outline = lines["BEACON's boundary"]
    expected = np.array(_BOUNDARY + _BOUNDARY[:1])
    assert np.allclose(
        outline.get_xydata(), expected[:, ::-1]
    ), "The outline: BEACON's boundary, closed, drag across and lift up"
    (points,) = axes.collections
    means = [repeatability.trial_summary(w) for w in _windows()]
    assert np.allclose(
        points.get_offsets(),
        [[m["drag_mn"], m["lift_mn"]] for m in means],
    ), "One point per trial, at its means; none of BEACON's"
    ellipses = [p for p in axes.patches if isinstance(p, Ellipse)]
    assert len(ellipses) == 2, f"One ellipse per trial, got {axes.patches}"
    assert all(
        0 < (e.get_alpha() or 1.0) < 1 for e in ellipses
    ), "The ellipses are translucent"
    beacon = lines["BEACON's measurement"]
    assert isinstance(beacon, Line2D), f"BEACON's point is a marker: {beacon}"
    assert np.allclose(beacon.get_xydata(), [[12.0, 60.0]]), "BEACON's point"


def test_the_lift_to_drag_figure_shows_each_trial_and_their_spread(
    tmp_path: Path,
) -> None:
    """Each trial's L/D with its readings' 1 sigma, then across trials.

    The trials' mean and its 1 sigma band say how repeatable the pose is;
    BEACON's own L/D is drawn for comparison.
    """
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    ldmax = repeatability.ldmax_pose(beacon_run)
    summaries = [repeatability.trial_summary(w) for w in _windows()]

    figure = repeatability.lift_to_drag_figure(summaries, ldmax)

    (axes,) = figure.axes
    (trials,) = axes.containers
    assert isinstance(
        trials, ErrorbarContainer
    ), f"The trials are drawn with error bars: {trials}"
    data_line, _, (bars,) = trials.lines
    assert np.allclose(
        data_line.get_xydata(),
        [[1, summaries[0]["lift_to_drag"]], [2, summaries[1]["lift_to_drag"]]],
    ), "Trial number across, its L/D up"
    spans = [segment[:, 1] for segment in bars.get_segments()]
    assert np.allclose(
        [top - bottom for bottom, top in spans],
        [2 * s["lift_to_drag_std"] for s in summaries],
    ), "Each trial's bar is its readings' L/D +-1 sigma"
    _, labels = axes.get_legend_handles_labels()
    ld = [s["lift_to_drag"] for s in summaries]
    assert any(
        label.startswith("mean of the trials") and f"{np.mean(ld):.2f}" in label
        for label in labels
    ), f"The trials' mean, with its value: {labels}"
    assert "±1 std across the trials" in labels, labels
    assert "BEACON's measurement" in labels, labels


def test_the_figures_can_be_drawn_again_from_a_tests_folder(
    tmp_path: Path,
) -> None:
    """From the tables and test.json alone, e.g. after a run cut short."""
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    out = beacon_run / "repeatability" / "2026-10-28_15-40-12"
    repeatability.write_report(out, _windows(), _test_info(beacon_run))
    for name in (repeatability.FORCES_PNG, repeatability.LD_PNG):
        (out / name).unlink()

    assert repeatability.main([str(out)]) == 0, "Drawing again succeeds"

    for name in (repeatability.FORCES_PNG, repeatability.LD_PNG):
        assert (out / name).stat().st_size > 0, f"{name} must be drawn again"


def test_a_beacon_run_without_a_boundary_still_gets_its_figures(
    tmp_path: Path,
) -> None:
    """A campaign too small for a boundary: the trials are drawn alone."""
    beacon_run = _beacon_run(tmp_path, _TRIALS)
    out = beacon_run / "repeatability" / "t"

    repeatability.write_report(out, _windows(), _test_info(beacon_run))

    assert (
        repeatability.read_boundary(beacon_run) is None
    ), "No boundary.csv: no outline"
    assert (
        out / repeatability.FORCES_PNG
    ).stat().st_size > 0, "The trials are drawn without an outline"
