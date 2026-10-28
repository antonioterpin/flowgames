r"""The foil's L/D-max repeatability test: one pose, measured again and again.

The pose is the one with the highest lift over drag in a BEACON run
(:func:`ldmax_pose`). The test sends it ``trials`` times, each time
holding it, keeping every load cell reading over a window, then resting
at neutral. Its report goes in the BEACON run's ``repeatability/<test>/``
folder, so each BEACON campaign keeps the tests of its best pose:

- ``ldmax_repeatability_raw.csv``: every reading of every trial;
- ``ldmax_repeatability_summary.csv``: each trial's means and spreads of
  lift, drag and each reading's lift over drag;
- ``test.json``: the pose, the BEACON run and the test's settings;
- ``ldmax_repeatability.png``: drag across and lift up, BEACON's boundary
  as an outline, each trial at its means with its 1 sigma ellipse;
- ``ldmax_repeatability_ld.png``: each trial's lift over drag with its
  readings' spread, and the trials' mean and spread.

The figures can be drawn again from a test's tables:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.repeatability \
        <beacon run>/repeatability/<test>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse

from experiments.foil_control.setup_v1.optimum import (
    DRAG_FLOOR_MN,
    lift_to_drag,
)
from experiments.open_loop_optimization.foil_v1.campaign import JOINTS

__all__ = [
    "FORCES_PNG",
    "LD_PNG",
    "RAW_CSV",
    "REPEATABILITY_DIR",
    "SUMMARY_CSV",
    "TEST_JSON",
    "LdMaxPose",
    "draw_report",
    "forces_figure",
    "ldmax_pose",
    "lift_to_drag_figure",
    "main",
    "read_boundary",
    "std_ellipse",
    "trial_summary",
    "write_report",
    "write_tables",
]

# The folder, inside a BEACON run's, that holds its repeatability tests.
REPEATABILITY_DIR = "repeatability"
RAW_CSV = "ldmax_repeatability_raw.csv"
SUMMARY_CSV = "ldmax_repeatability_summary.csv"
TEST_JSON = "test.json"
FORCES_PNG = "ldmax_repeatability.png"
LD_PNG = "ldmax_repeatability_ld.png"

_RAW_FIELDS = ("trial", "time_s", "lift_mn", "drag_mn")
_SUMMARY_FIELDS = (
    "n_readings",
    "lift_mn",
    "lift_std_mn",
    "drag_mn",
    "drag_std_mn",
    "lift_to_drag",
    "lift_to_drag_std",
)
_BEACON = "crimson"


@dataclass(frozen=True)
class LdMaxPose:
    """BEACON's trial with the highest lift over drag.

    Attributes:
        trial_id: The trial's id in ``trials.jsonl``.
        pose_deg: Its 7 joint angles, joint 1 first, FlowGames' degrees.
        lift_mn: The lift BEACON measured, mN.
        drag_mn: The drag BEACON measured, mN.
        lift_to_drag: Their ratio, drag floored at 1 mN.
    """

    trial_id: str
    pose_deg: tuple[float, ...]
    lift_mn: float
    drag_mn: float
    lift_to_drag: float

    def as_dict(self) -> dict[str, Any]:
        """The pose as ``test.json`` records it."""
        record = asdict(self)
        record["pose_deg"] = list(self.pose_deg)
        return record

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> LdMaxPose:
        """The pose from ``test.json``'s record of it."""
        return cls(
            trial_id=str(record["trial_id"]),
            pose_deg=tuple(float(a) for a in record["pose_deg"]),
            lift_mn=float(record["lift_mn"]),
            drag_mn=float(record["drag_mn"]),
            lift_to_drag=float(record["lift_to_drag"]),
        )


def _finite(value: object) -> TypeGuard[float]:
    return isinstance(value, (int, float)) and math.isfinite(value)


def ldmax_pose(beacon_run: Path) -> LdMaxPose:
    """The trial with the highest lift over drag in a BEACON run.

    Lift over drag as the reward computes it, drag floored at 1 mN. A
    trial without a finite lift and drag (one the load cell could not
    measure) is skipped.

    Args:
        beacon_run: The BEACON run's output folder, holding
            ``trials.jsonl``.

    Returns:
        The trial's pose and BEACON's measurement of it.

    Raises:
        ValueError: If the folder has no ``trials.jsonl``, or no trial in
            it was measured.
    """
    log = Path(beacon_run) / "trials.jsonl"
    if not log.is_file():
        raise ValueError(
            f"{beacon_run} has no trials.jsonl: name a BEACON run's output "
            "folder."
        )
    best: LdMaxPose | None = None
    for line in log.read_text().splitlines():
        if not line.strip():
            continue
        trial = json.loads(line)
        scores = trial.get("scores") or {}
        lift, drag = scores.get("lift_mn"), scores.get("drag_mn")
        if not (_finite(lift) and _finite(drag)):
            continue
        pose = LdMaxPose(
            trial_id=str(trial["trial_id"]),
            pose_deg=tuple(float(trial["params"][j]) for j in JOINTS),
            lift_mn=float(lift),
            drag_mn=float(drag),
            lift_to_drag=lift_to_drag(float(lift), float(drag)),
        )
        if best is None or pose.lift_to_drag > best.lift_to_drag:
            best = pose
    if best is None:
        raise ValueError(
            f"No trial in {log} was measured: no lift and drag to compare."
        )
    return best


def trial_summary(readings: np.ndarray) -> dict[str, float]:
    """One trial's means and spreads, from every good reading.

    A reading the load cell lost (NaN) is left out. Each reading's lift
    over drag has its drag floored at 1 mN, as the reward does. The
    spreads are the readings' own (population) standard deviations.

    Args:
        readings: Rows of (time since the window opened, lift, drag), s
            and mN.

    Returns:
        ``n_readings``, then the mean and spread of lift, drag and lift
        over drag; NaN when no reading is good.
    """
    rows = np.asarray(readings, dtype=float).reshape(-1, 3)
    good = rows[np.isfinite(rows[:, 1:]).all(axis=1)]
    if not len(good):
        return {"n_readings": 0} | {f: math.nan for f in _SUMMARY_FIELDS[1:]}
    lift, drag = good[:, 1], good[:, 2]
    ratio = lift / np.maximum(drag, DRAG_FLOOR_MN)
    return {
        "n_readings": len(good),
        "lift_mn": float(lift.mean()),
        "lift_std_mn": float(lift.std()),
        "drag_mn": float(drag.mean()),
        "drag_std_mn": float(drag.std()),
        "lift_to_drag": float(ratio.mean()),
        "lift_to_drag_std": float(ratio.std()),
    }


def std_ellipse(points: np.ndarray) -> tuple[float, float, float]:
    """The 1 sigma ellipse of a cloud of points.

    Args:
        points: Rows of (x, y).

    Returns:
        The ellipse's full width along its long axis, its full height
        across, and the long axis's angle from x, deg, as matplotlib's
        ``Ellipse`` takes them.
    """
    cloud = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(cloud) < 2:
        return 0.0, 0.0, 0.0
    variances, axes = np.linalg.eigh(np.cov(cloud.T, bias=True))
    long_axis = axes[:, 1]
    angle = math.degrees(math.atan2(long_axis[1], long_axis[0]))
    short, long = np.sqrt(np.maximum(variances, 0.0))
    return 2.0 * float(long), 2.0 * float(short), angle


# --------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------- #
def write_tables(
    out_dir: Path, windows: Sequence[np.ndarray], test: Mapping[str, Any]
) -> None:
    """Writes the readings, the per-trial summary and ``test.json``.

    Args:
        out_dir: The test's folder; made if missing.
        windows: Each trial's readings, rows of (time since its window
            opened, lift, drag), in trial order.
        test: What ``test.json`` records: the BEACON run (``beacon_run``),
            the pose (``ldmax``, :meth:`LdMaxPose.as_dict`) and the test's
            settings.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / RAW_CSV).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(_RAW_FIELDS)
        for trial, rows in enumerate(windows, start=1):
            for time_s, lift, drag in np.asarray(rows).reshape(-1, 3):
                writer.writerow(
                    [trial, float(time_s), float(lift), float(drag)]
                )
    with (out_dir / SUMMARY_CSV).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("trial", *_SUMMARY_FIELDS))
        for trial, rows in enumerate(windows, start=1):
            summary = trial_summary(rows)
            writer.writerow([trial, *(summary[k] for k in _SUMMARY_FIELDS)])
    (out_dir / TEST_JSON).write_text(json.dumps(dict(test), indent=2) + "\n")


def write_report(
    out_dir: Path, windows: Sequence[np.ndarray], test: Mapping[str, Any]
) -> None:
    """Writes the tables (see :func:`write_tables`), then both figures.

    Args:
        out_dir: The test's folder; made if missing.
        windows: Each trial's readings, in trial order.
        test: What ``test.json`` records.
    """
    write_tables(out_dir, windows, test)
    draw_report(out_dir)


def draw_report(out_dir: Path) -> None:
    """Draws both figures from a test's readings and ``test.json``.

    Args:
        out_dir: The test's folder, as :func:`write_tables` left it.
    """
    out_dir = Path(out_dir)
    test = json.loads((out_dir / TEST_JSON).read_text())
    ldmax = LdMaxPose.from_dict(test["ldmax"])
    windows = _read_windows(out_dir / RAW_CSV)
    boundary = read_boundary(Path(test["beacon_run"]))
    forces_figure(boundary, windows, ldmax).savefig(
        out_dir / FORCES_PNG, dpi=120
    )
    lift_to_drag_figure([trial_summary(w) for w in windows], ldmax).savefig(
        out_dir / LD_PNG, dpi=120
    )


def _read_windows(path: Path) -> list[np.ndarray]:
    """Each trial's readings back from the raw CSV, in trial order."""
    trials: dict[int, list[list[float]]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            trials.setdefault(int(row["trial"]), []).append(
                [
                    float(row["time_s"]),
                    float(row["lift_mn"]),
                    float(row["drag_mn"]),
                ]
            )
    return [np.array(trials[t]) for t in sorted(trials)]


def read_boundary(beacon_run: Path) -> np.ndarray | None:
    """BEACON's boundary, from its ``boundary.csv``.

    Args:
        beacon_run: The BEACON run's output folder.

    Returns:
        Rows of (lift, drag) in loop order, or None when the campaign drew
        no boundary.
    """
    path = Path(beacon_run) / "boundary.csv"
    if not path.is_file():
        return None
    with path.open(newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["boundary_order"]))
    if len(rows) < 3:
        return None
    return np.array([[float(r["lift_mn"]), float(r["drag_mn"])] for r in rows])


def forces_figure(
    boundary: np.ndarray | None,
    windows: Sequence[np.ndarray],
    ldmax: LdMaxPose,
) -> Figure:
    """Drag across, lift up: BEACON's boundary and the test's trials.

    The boundary is drawn as a closed outline, without BEACON's points.
    Each trial is a point at its means with a translucent 1 sigma ellipse
    of its readings, coloured from early to late; BEACON's own
    measurement of the pose is a star.

    Args:
        boundary: BEACON's boundary, rows of (lift, drag) in loop order,
            or None.
        windows: Each trial's readings, in trial order.
        ldmax: The pose, with BEACON's measurement of it.

    Returns:
        The figure.
    """
    figure = Figure(figsize=(7, 6))
    axes = figure.subplots()
    if boundary is not None:
        loop = np.vstack([boundary, boundary[:1]])
        axes.plot(
            loop[:, 1],
            loop[:, 0],
            "-",
            color="0.45",
            linewidth=1.2,
            label="BEACON's boundary",
        )
    summaries = [trial_summary(w) for w in windows]
    colours = [
        colormaps["viridis"](i / max(1, len(windows) - 1))
        for i in range(len(windows))
    ]
    for rows, summary, colour in zip(windows, summaries, colours, strict=True):
        good = np.asarray(rows, dtype=float).reshape(-1, 3)
        good = good[np.isfinite(good[:, 1:]).all(axis=1)]
        width, height, angle = std_ellipse(good[:, [2, 1]])
        axes.add_patch(
            Ellipse(
                (summary["drag_mn"], summary["lift_mn"]),
                width,
                height,
                angle=angle,
                facecolor=colour,
                edgecolor=colour,
                alpha=0.2,
            )
        )
    axes.scatter(
        [s["drag_mn"] for s in summaries],
        [s["lift_mn"] for s in summaries],
        c=colours,
        s=20,
        zorder=3,
        label="trial, with its readings' 1 std ellipse",
    )
    axes.plot(
        [ldmax.drag_mn],
        [ldmax.lift_mn],
        marker="*",
        markersize=14,
        linestyle="none",
        color=_BEACON,
        label="BEACON's measurement",
    )
    axes.set_xlabel("drag (mN)")
    axes.set_ylabel("lift (mN)")
    axes.set_title(f"L/D-max pose ({ldmax.trial_id}), {len(windows)} trials")
    axes.legend()
    return figure


def lift_to_drag_figure(
    summaries: Sequence[Mapping[str, float]], ldmax: LdMaxPose
) -> Figure:
    """Each trial's lift over drag, and how repeatable it is.

    Each trial is a point at its readings' mean L/D with their 1 sigma.
    The trials' mean, with a band of their 1 sigma, says how repeatable
    the pose is; BEACON's own L/D is drawn dashed for comparison.

    Args:
        summaries: Each trial's :func:`trial_summary`, in trial order.
        ldmax: The pose, with BEACON's measurement of it.

    Returns:
        The figure.
    """
    figure = Figure(figsize=(7, 4.5))
    axes = figure.subplots()
    trials = np.arange(1, len(summaries) + 1)
    ratios = np.array([s["lift_to_drag"] for s in summaries], dtype=float)
    spreads = np.array([s["lift_to_drag_std"] for s in summaries], dtype=float)
    mean = float(np.nanmean(ratios)) if len(ratios) else math.nan
    spread = float(np.nanstd(ratios)) if len(ratios) else math.nan
    axes.axhspan(
        mean - spread,
        mean + spread,
        color="C0",
        alpha=0.15,
        label="±1 std across the trials",
    )
    axes.axhline(
        mean,
        color="C0",
        linewidth=1.2,
        label=f"mean of the trials: {mean:.2f} ± {spread:.2f}",
    )
    axes.errorbar(
        trials,
        ratios,
        yerr=spreads,
        fmt="o",
        color="C0",
        capsize=3,
        label="trial, ±1 std of its readings",
    )
    axes.axhline(
        ldmax.lift_to_drag,
        color=_BEACON,
        linestyle="--",
        label="BEACON's measurement",
    )
    axes.set_xlabel("trial")
    axes.set_ylabel("lift over drag")
    axes.set_title(f"L/D-max pose ({ldmax.trial_id}): lift over drag")
    axes.legend()
    return figure


def main(argv: Sequence[str] | None = None) -> int:
    """Draws a test's figures again from its tables.

    Args:
        argv: The command line's arguments, without the program's name.

    Returns:
        0, the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Draw an L/D-max repeatability test's figures again."
    )
    parser.add_argument(
        "test_dir",
        type=Path,
        help="The test's folder: <beacon run>/repeatability/<test>.",
    )
    args = parser.parse_args(argv)
    draw_report(args.test_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
