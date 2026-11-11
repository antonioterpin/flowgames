"""Chart data of the run viewer: binning, episode views and step views."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from flowgames.run_viewer.logs import RunIndex
from flowgames.run_viewer.views import (
    bin_stats,
    compact,
    edges_over,
    section_view,
    steps_view,
    zoom_range,
)

from .support import metric, run_lines, write_lines


@pytest.fixture
def index(tmp_path: Path) -> RunIndex:
    """The small two-episode run, fully read."""
    log = tmp_path / "log.jsonl"
    write_lines(log, run_lines())
    run = RunIndex(log, tmp_path / "cache")
    run.read()
    return run


def test_bin_stats_summarizes_each_bin_and_leaves_empty_ones_nan() -> None:
    """Count, mean, std, min and max per bin; NaN values are skipped."""
    x = np.array([0.0, 0.5, 1.0, 1.5, 3.5])
    v = np.array([1.0, 3.0, np.nan, 5.0, 7.0])
    out = bin_stats(x, v, np.array([0.0, 1.0, 2.0, 3.0, 4.0]))
    assert out["count"].tolist() == [2, 1, 0, 1], "NaN is not counted"
    assert out["mean"][0] == pytest.approx(2.0), "Mean of the first bin"
    assert out["std"][0] == pytest.approx(1.0), "Population std"
    assert (out["min"][1], out["max"][3]) == (5.0, 7.0), "Extremes per bin"
    assert np.isnan(out["mean"][2]), "An empty bin has no mean"


def test_bin_stats_of_nothing_is_all_nan() -> None:
    """No values, or no bins, return empty statistics."""
    out = bin_stats(np.empty(0), np.empty(0), np.array([0.0, 1.0]))
    assert np.isnan(out["mean"]).all(), "No values: NaN"
    assert (
        bin_stats(np.ones(2), np.ones(2), np.array([0.0]))["mean"].size == 0
    ), "A single edge makes no bin"


@pytest.mark.parametrize(
    ("avg", "bins"), [("auto", 10), ("episode", 10), ("2", 5), ("0.0001", 3000)]
)
def test_edges_follow_the_averaging(avg, bins) -> None:
    """``n`` bins, or bins ``avg`` seconds wide, at most a few thousand."""
    edges = edges_over(0.0, 10.0, 10, avg)
    assert len(edges) - 1 == bins, f"avg={avg} makes {bins} bins"
    assert edges[0] == 0.0, "The first edge is the range's start"


def test_zoom_range_uses_a_valid_zoom_only() -> None:
    """A zoom with x1 <= x0 is ignored."""
    assert zoom_range({"x0": "2", "x1": "5"}, 0.0, 9.0) == (2.0, 5.0), "Zoom"
    assert zoom_range({"x0": "5", "x1": "2"}, 0.0, 9.0) == (
        0.0,
        9.0,
    ), "An inverted zoom shows everything"


def test_compact_rounds_to_five_digits_and_keeps_gaps() -> None:
    """Short JSON: five significant digits, NaN and inf as None."""
    assert compact(np.array([123456.0, 0.000123456, 0.0, np.nan, -np.inf])) == [
        123460.0,
        0.00012346,
        0.0,
        None,
        None,
    ], "Rounded, with gaps as None"


def test_run_view_draws_foil_and_propellers_on_the_runs_time(index) -> None:
    """New sections bin like the old ones; episodes run back to back."""
    view = section_view(index, {"section": "propellers", "n": "20"})
    assert view["view"] == "run", "The whole-run view by default"
    assert [b["start"] for b in view["boundaries"]] == [
        0.0,
        2.0,
    ], "Episode 1 starts where episode 0 ended"
    (panel,) = view["panels"]
    assert (panel["group"], panel["components"]) == (
        "propellers/measured_speed",
        [0, 1],
    ), "Both propellers on one chart"
    second = [v for v in panel["series"][1]["mean"] if v is not None]
    assert (second[0], second[-1]) == (
        0.0,
        300.0,
    ), "Propeller 2 stalled in episode 0 and ran in episode 1"


def test_run_view_can_average_per_episode(index) -> None:
    """One bin per episode, with its std."""
    view = section_view(index, {"section": "loadcell", "avg": "episode"})
    (series,) = view["panels"][0]["series"]
    assert series["mean"] == [25.0, 26.0], "One mean per episode"
    assert set(series) == {"component", "mean", "std"}, "Averages carry a std"
    zoomed = section_view(
        index, {"section": "loadcell", "avg": "episode", "x0": "2.5", "x1": "9"}
    )
    assert zoomed["x"] == [3.25], "A zoom keeps the episodes it overlaps"


@pytest.mark.parametrize("lines", ["band", "each"])
def test_episodes_view_overlays_episodes(index, lines) -> None:
    """Each episode, or their mean and std, on the episode's time."""
    view = section_view(
        index,
        {"section": "foil", "view": "episodes", "lines": lines, "n": "20"},
    )
    assert view["episodes"] == [0, 1], "Both episodes"
    series = view["panels"][0]["series"][0]
    if lines == "each":
        assert len(series["episodes"]) == 2, "One line per episode"
    else:
        assert max(c for c in series["count"]) == 2, "Means over two episodes"


def test_episode_range_limits_the_view(index) -> None:
    """``first`` and ``last`` pick episodes, 0-based."""
    view = section_view(index, {"section": "agent0", "first": "1", "last": "1"})
    assert [b["episode"] for b in view["boundaries"]] == [1], "Episode 1 only"


@pytest.mark.parametrize(
    ("section", "x", "group"),
    [
        ("@episode", "episode", "data_collection/loadcell.forces_reference"),
        ("@trial", "trial", "scores/drag_mn"),
        ("@transport", "sample", "environment/transport/queue_depth"),
    ],
)
def test_step_sections_draw_against_their_index(
    index, section, x, group
) -> None:
    """Per episode, per trial and per sample, numbered from 1."""
    view = section_view(index, {"section": section})
    assert view["x"] == x, f"{section} counts {x}s"
    assert [p["group"] for p in view["panels"]] == [
        group
    ], "The score and durations are left out"
    assert view["panels"][0]["series"][0]["x"] == [1.0, 2.0], "From 1"


def test_steps_view_bins_long_series() -> None:
    """A line longer than ``n`` is binned with its extremes."""
    steps = {"k": [float(i) for i in range(100)]}
    groups = [{"group": "k", "components": None, "keys": ["k"]}]
    (series,) = steps_view(steps, groups, 10, "sample")["panels"][0]["series"]
    assert len(series["x"]) == 10, "Ten bins"
    assert (series["min"][0], series["max"][0]) == (
        0.0,
        9.0,
    ), "First ten values"
    short = steps_view({"k": [1.0, 2.0]}, groups, 10, "sample")
    assert "min" not in short["panels"][0]["series"][0], "Short lines go whole"


def test_a_step_section_without_data_has_no_panels(tmp_path: Path) -> None:
    """Asking for an empty step section returns nothing to draw."""
    log = tmp_path / "log.jsonl"
    write_lines(
        log, [metric("flowgames.summary.agent0", {"agent0/score": 1.0})]
    )
    run = RunIndex(log, tmp_path / "cache")
    run.read()
    assert (
        section_view(run, {"section": "@episode"})["panels"] == []
    ), "The score alone makes no per-episode chart"
