"""Tests for repeated foil measurements and report generation.

Cover pose selection, force and L/D statistics, dispersion ellipses, saved
reports, episode actions and interrupted runs using fake devices.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, cast

import goggles as gg
import numpy as np
import pytest
from matplotlib.container import ErrorbarContainer
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from experiments.foil_control.setup_v1 import repeatability
from experiments.replay.shared.agents.replay import launcher as replay_launcher
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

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
    outline = lines["BEACON boundary"]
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
    beacon = lines["BEACON measurement"]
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
        label.startswith("Mean across trials") and f"{np.mean(ld):.2f}" in label
        for label in labels
    ), f"The trials' mean, with its value: {labels}"
    assert "±1 std across trial means" in labels, labels
    assert "BEACON ratio of mean forces" in labels, labels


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
    """Draw repeated measurements even when no boundary is available."""
    beacon_run = _beacon_run(tmp_path, _TRIALS)
    out = beacon_run / "repeatability" / "t"

    repeatability.write_report(out, _windows(), _test_info(beacon_run))

    assert (
        repeatability.read_boundary(beacon_run) is None
    ), "No boundary.csv: no outline"
    assert (
        out / repeatability.FORCES_PNG
    ).stat().st_size > 0, "The trials are drawn without an outline"


# --------------------------------------------------------------------- #
# The test, run by its agent
# --------------------------------------------------------------------- #
_ACTION = "foil.target_angles"
_FORCES = "loadcell.forces"


class _FakeEnv:
    """Bounded episodes with optional interruption during a trial."""

    def __init__(
        self, episode_steps: int, stop_after: int | None = None
    ) -> None:
        self.episode_steps = episode_steps
        self.stop_after = stop_after
        self.steps = 0
        self.finished = False
        self.actions: list[np.ndarray] = []
        self.resets = 0
        self.closed = False

    def reset(self) -> tuple[dict[str, Any], dict[str, Any]]:
        self.resets += 1
        if self.resets > 3:
            raise FlowGamesRunDoneError("The run is over.")
        self.steps = 0
        return {}, {}

    def step(
        self, action: dict[str, np.ndarray]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self.stop_after is not None and len(self.actions) >= self.stop_after:
            raise FlowGamesRunDoneError("Interrupted")
        self.steps += 1
        self.actions.append(np.asarray(action[_ACTION]))
        observation = {_FORCES: np.array([1.0, 1.0])}
        ended = self.steps > self.episode_steps
        return observation, 0.0, ended, False, {}

    def finish_run(self) -> None:
        self.finished = True

    def close(self) -> None:
        self.closed = True


class _RecordedReadings:
    """Count the sensor windows emitted by a simulated replay observer."""

    def __init__(self) -> None:
        self.windows = 0


def _run_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: _FakeEnv,
    *,
    trials: int = 3,
) -> tuple[Path, Path, _RecordedReadings]:
    """Run the test's agent on the fake environment and raw log.

    Returns the BEACON run, the test's folder and the raw log.
    """
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    out = beacon_run / "repeatability" / "2026-10-28_15-40-12"
    readings = _RecordedReadings()

    monkeypatch.setattr(replay_launcher, "make_env", lambda *args: env)
    config = {
        "env_wrapper_config": {"action_descriptions": {_ACTION: {}}},
        "forces_topic": _FORCES,
        "pose_deg": list(_POSE),
        "max_angle_deg": [5.0] * 7,
        "settle_steps": 2,
        "window_steps": 3,
        "neutral_steps": 2,
        "episodes": trials,
        "action_topic": _ACTION,
        "motor_names": [str(i) for i in range(len(_POSE))],
        "action_format": "vector",
        "clock": "steps",
        "on_exhausted": "hold",
        "events": {
            str(i): [(0, angle / 5.0), (5, 0.0)]
            for i, angle in enumerate(_POSE)
        },
        "out_dir": str(out),
        "test": _test_info(beacon_run),
    }
    repeatability.attach_repeatability_storage(config, load_cell_name="test")
    raw_logger = gg.get_logger(
        __name__,
        scope=f"{repeatability.RAW_FORCES_SCOPE}.test",
        with_metrics=True,
    )

    class ObservedReplay(repeatability.RepeatabilityReport):
        def record(self, episode: int, window: Any) -> None:
            rows = _windows()[0]
            for timestamp, (_, lift, drag) in zip(
                np.linspace(window.start_s, window.end_s, len(rows)),
                rows,
                strict=True,
            ):
                raw_logger.push(
                    {
                        "time_s": float(timestamp),
                        "lift_mn": float(lift),
                        "drag_mn": float(drag),
                    },
                    step=round(timestamp * 1e9),
                    name="raw_forces",
                )
            timestamp = float(np.nextafter(window.end_s, np.inf))
            raw_logger.push(
                {"time_s": timestamp, "lift_mn": 0.0, "drag_mn": 0.0},
                step=round(timestamp * 1e9),
                name="raw_forces",
            )
            super().record(episode, window)
            readings.windows += 1

    try:
        replay_launcher.launch_replay_agent(
            config,
            agents_config=cast(Any, None),
            network_config=cast(Any, None),
            observer_factory=ObservedReplay,
        )
    finally:
        gg.finish()
    repeatability.draw_report(out)
    return beacon_run, out, readings


def test_each_trial_holds_the_pose_then_rests_at_neutral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold and measure a normalized pose, then rest, once per episode."""
    env = _FakeEnv(episode_steps=7)

    _, _, readings = _run_test(tmp_path, monkeypatch, env)

    pose = np.array(_POSE) / 5.0
    for trial in range(3):
        steps = env.actions[8 * trial : 8 * (trial + 1)]
        assert all(
            np.allclose(a, pose) for a in steps[:5]
        ), f"Trial {trial + 1} holds the pose 2 + 3 steps: {steps[:5]}"
        assert all(
            np.allclose(a, 0.0) for a in steps[5:]
        ), f"Then rests at neutral 2 steps: {steps[5:]}"
    assert len(env.actions) == 3 * 8, "Each episode has its own terminal step"
    assert env.resets == 3, "Each trial starts a fresh episode"
    assert env.finished, "The run finishes without an extra reset"
    assert (
        readings.windows == 3
    ), f"One window per trial, got {readings.windows}"
    assert env.closed, "The agent closes its environment"


def test_the_test_writes_its_report_in_the_beacon_runs_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every reading of the 3 trials, their summary, test.json, figures."""
    env = _FakeEnv(episode_steps=7)

    beacon_run, out, _ = _run_test(tmp_path, monkeypatch, env)

    with (out / repeatability.SUMMARY_CSV).open() as f:
        summary = list(csv.DictReader(f))
    assert [s["trial"] for s in summary] == ["1", "2", "3"], summary
    with (out / repeatability.RAW_CSV).open() as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 3 * len(_windows()[0]), f"Every reading: {raw}"
    test = json.loads((out / repeatability.TEST_JSON).read_text())
    assert test == _test_info(beacon_run), f"Got {test}"
    for name in (repeatability.FORCES_PNG, repeatability.LD_PNG):
        assert (out / name).stat().st_size > 0, f"{name} must be drawn"


def test_a_test_cut_short_keeps_its_finished_trials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run ends during trial 3: trials 1 and 2 are reported, drawn."""
    env = _FakeEnv(episode_steps=7, stop_after=2 * 8 + 3)

    _, out, _ = _run_test(tmp_path, monkeypatch, env)

    with (out / repeatability.SUMMARY_CSV).open() as f:
        summary = list(csv.DictReader(f))
    assert [s["trial"] for s in summary] == ["1", "2"], summary
    assert (
        out / repeatability.FORCES_PNG
    ).stat().st_size > 0, "The finished trials are drawn"
    assert env.closed, "The agent closes its environment"


def test_redrawing_preserves_empty_trials(tmp_path: Path) -> None:
    """Empty and invalid windows remain in the report without warnings."""
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    out = tmp_path / "report"
    windows = [np.empty((0, 3)), np.array([[0.0, np.nan, np.nan]])]
    repeatability.write_report(out, windows, _test_info(beacon_run))
    restored = repeatability._recorded_windows(out)
    assert len(restored) == 2, "Both trials must survive regeneration"
    assert restored[0].shape == (0, 3), "The empty trial retains its position"
    assert (out / repeatability.LD_PNG).is_file(), "Invalid data can be plotted"


def test_redrawing_from_another_directory_keeps_the_source_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relative source path is resolved when the measurements are saved."""
    source = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    test = _test_info(source)
    test["beacon_run"] = source.name
    out = tmp_path / "report"
    monkeypatch.chdir(tmp_path)
    repeatability.write_tables(out, _windows(), test)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    boundaries: list[np.ndarray | None] = []
    original = repeatability.forces_figure

    def capture(boundary: np.ndarray | None, *args: Any) -> Any:
        boundaries.append(boundary)
        return original(boundary, *args)

    monkeypatch.setattr(repeatability, "forces_figure", capture)
    repeatability.draw_report(out)
    assert (
        boundaries[0] is not None
    ), "Changing directories must not hide the source boundary"
    np.testing.assert_allclose(boundaries[0], _BOUNDARY)
    assert (
        test["beacon_run"] == source.name
    ), "Saving must not mutate caller metadata"


def test_reports_regenerate_from_goggles_records_without_csv_exports(
    tmp_path: Path,
) -> None:
    """CSV tables are derived output; Goggles retains each completed trial."""
    beacon_run = _beacon_run(tmp_path, _TRIALS, _BOUNDARY)
    out = tmp_path / "report"
    repeatability.write_report(out, _windows(), _test_info(beacon_run))
    for name in (
        repeatability.RAW_CSV,
        repeatability.SUMMARY_CSV,
        repeatability.FORCES_PNG,
        repeatability.LD_PNG,
    ):
        (out / name).unlink()
    repeatability.draw_report(out)
    restored = repeatability._recorded_windows(out)
    for actual, expected in zip(restored, _windows(), strict=True):
        np.testing.assert_allclose(actual, expected, equal_nan=True)
    assert (
        out / repeatability.SUMMARY_CSV
    ).is_file(), "Summary CSV is recreated"
    assert (out / repeatability.FORCES_PNG).is_file(), "Figure is recreated"


def test_completed_trial_is_saved_when_run_stops_during_neutral_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop after measurement retains that window without another reset."""
    env = _FakeEnv(episode_steps=7, stop_after=5)
    _, out, readings = _run_test(tmp_path, monkeypatch, env)
    assert readings.windows == 1, "The completed measurement survives"
    assert (
        len(repeatability._recorded_windows(out)) == 1
    ), "Goggles stores the trial"
    assert env.closed, "Replay closes its connection"
    assert env.finished, "Replay completes shutdown"
