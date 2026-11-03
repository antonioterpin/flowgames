r"""Repeat measurements of the BEACON pose with the highest lift-to-drag ratio.

The agent runs one trial per episode, recording raw load-cell readings after
settling at the selected pose, then resting at neutral. Tables are saved
after each completed trial under ``<beacon_run>/repeatability/<run>/``.
Figures show force dispersion and variation across repeated measurements.

Regenerate figures from the saved tables with:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.repeatability \
        <beacon_run>/repeatability/<run>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import signal
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TypeGuard

import goggles as gg
import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from matplotlib.ticker import MaxNLocator
from tinyros import TinyNetworkConfig

from experiments.foil_control.setup_v1.optimum import (
    DRAG_FLOOR_MN,
    lift_to_drag,
)
from experiments.open_loop_optimization.foil_v1.campaign import JOINTS
from experiments.open_loop_optimization.foil_v1.session import (
    pose_evaluator,
)
from experiments.open_loop_optimization.shared.episode import (
    IncompleteEpisodeError,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.environment.wrappers.gymnasium_env import make_env
from flowgames.loadcell.raw_log import RawReadings

logger = gg.get_logger(
    "flowgames.experiments.foil_control.repeatability",
    scope="flowgames.experiments.foil_control.repeatability",
)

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
    "launch_repeatability_agent",
    "ldmax_pose",
    "lift_to_drag_figure",
    "main",
    "read_boundary",
    "std_ellipse",
    "trial_summary",
    "write_report",
    "write_tables",
]

# Repeatability reports are grouped under the source BEACON run.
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
    """Recorded trial with the highest ratio of mean lift to mean drag.

    Attributes:
        trial_id: The trial's id in ``trials.jsonl``.
        pose_deg: Joint angles in geometric order, degrees.
        lift_mn: The lift BEACON measured, mN.
        drag_mn: The drag BEACON measured, mN.
        lift_to_drag: Ratio of means, using the reward's drag floor.
    """

    trial_id: str
    pose_deg: tuple[float, ...]
    lift_mn: float
    drag_mn: float
    lift_to_drag: float

    def as_dict(self) -> dict[str, Any]:
        """Serialize the selected pose for ``test.json``."""
        record = asdict(self)
        record["pose_deg"] = list(self.pose_deg)
        return record

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> LdMaxPose:
        """Restore a selected pose from report metadata."""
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
    """Select the recorded pose with the highest ratio of mean lift to drag.

    Use the reward's drag floor and skip trials with nonfinite forces.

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
    """Compute means and population deviations from finite force pairs.

    Average per-reading L/D using the reward's drag floor. This can differ
    from the ratio of mean forces used to select the BEACON pose.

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
    """Compute a population standard-deviation ellipse.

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
    """Save raw readings, trial summaries and report metadata.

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
    metadata = {**test, "beacon_run": str(Path(test["beacon_run"]).resolve())}
    (out_dir / TEST_JSON).write_text(json.dumps(metadata, indent=2) + "\n")


def write_report(
    out_dir: Path, windows: Sequence[np.ndarray], test: Mapping[str, Any]
) -> None:
    """Save measurement tables and draw both report figures.

    Args:
        out_dir: The test's folder; made if missing.
        windows: Each trial's readings, in trial order.
        test: What ``test.json`` records.
    """
    write_tables(out_dir, windows, test)
    draw_report(out_dir)


def draw_report(out_dir: Path) -> None:
    """Regenerate figures from saved measurements and metadata.

    Args:
        out_dir: The test's folder, as :func:`write_tables` left it.
    """
    out_dir = Path(out_dir)
    test = json.loads((out_dir / TEST_JSON).read_text())
    ldmax = LdMaxPose.from_dict(test["ldmax"])
    with (out_dir / SUMMARY_CSV).open(newline="") as f:
        trial_ids = [int(row["trial"]) for row in csv.DictReader(f)]
    windows = _read_windows(out_dir / RAW_CSV, trial_ids)
    boundary = read_boundary(Path(test["beacon_run"]))
    forces_figure(boundary, windows, ldmax).savefig(
        out_dir / FORCES_PNG, dpi=120
    )
    lift_to_drag_figure([trial_summary(w) for w in windows], ldmax).savefig(
        out_dir / LD_PNG, dpi=120
    )


def _read_windows(path: Path, trial_ids: Sequence[int]) -> list[np.ndarray]:
    """Read measurements in trial order, including empty trials."""
    trials: dict[int, list[list[float]]] = {trial: [] for trial in trial_ids}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            trials.setdefault(int(row["trial"]), []).append(
                [
                    float(row["time_s"]),
                    float(row["lift_mn"]),
                    float(row["drag_mn"]),
                ]
            )
    return [np.array(trials[t]).reshape(-1, 3) for t in sorted(trials)]


def read_boundary(beacon_run: Path) -> np.ndarray | None:
    """Read the estimated outcome boundary from ``boundary.csv``.

    Args:
        beacon_run: The BEACON run's output folder.

    Returns:
        Rows of (lift, drag) in loop order, or None when no boundary was
        exported.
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
    """Plot mean forces and their dispersion against the BEACON boundary.

    Ellipses show one population standard deviation. Colors indicate trial
    order; a star marks the source BEACON measurement.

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
            label="BEACON boundary",
        )
    summaries = [trial_summary(w) for w in windows]
    colours = [
        colormaps["viridis"](i / max(1, len(windows) - 1))
        for i in range(len(windows))
    ]
    for rows, summary, colour in zip(windows, summaries, colours, strict=True):
        good = np.asarray(rows, dtype=float).reshape(-1, 3)
        good = good[np.isfinite(good[:, 1:]).all(axis=1)]
        if not len(good):
            continue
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
        label="Trial means and reading standard deviations",
    )
    axes.plot(
        [ldmax.drag_mn],
        [ldmax.lift_mn],
        marker="*",
        markersize=14,
        linestyle="none",
        color=_BEACON,
        label="BEACON measurement",
    )
    axes.set_xlabel("drag (mN)")
    axes.set_ylabel("lift (mN)")
    axes.set_title(f"Selected pose ({ldmax.trial_id}), {len(windows)} trials")
    axes.legend()
    return figure


def lift_to_drag_figure(
    summaries: Sequence[Mapping[str, float]], ldmax: LdMaxPose
) -> Figure:
    """Plot mean per-reading L/D and its dispersion for each trial.

    A band shows one standard deviation across trial means. The dashed
    reference is BEACON's ratio of mean forces, which can differ from the
    mean of per-reading ratios.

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
    valid = ratios[np.isfinite(ratios)]
    mean = float(valid.mean()) if len(valid) else math.nan
    spread = float(valid.std()) if len(valid) else math.nan
    axes.axhspan(
        mean - spread,
        mean + spread,
        color="C0",
        alpha=0.15,
        label="±1 std across trial means",
    )
    axes.axhline(
        mean,
        color="C0",
        linewidth=1.2,
        label=f"Mean across trials: {mean:.2f} ± {spread:.2f}",
    )
    axes.errorbar(
        trials,
        ratios,
        yerr=spreads,
        fmt="o",
        color="C0",
        capsize=3,
        label="Mean per-reading L/D ±1 std",
    )
    axes.axhline(
        ldmax.lift_to_drag,
        color=_BEACON,
        linestyle="--",
        label="BEACON ratio of mean forces",
    )
    axes.set_xlabel("trial")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.set_ylabel("lift over drag")
    axes.set_title(f"Selected pose ({ldmax.trial_id}): lift over drag")
    axes.legend()
    return figure


# --------------------------------------------------------------------- #
# The test, as the foil experiment's agent
# --------------------------------------------------------------------- #
def launch_repeatability_agent(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Run the L/D-max repeatability test as the foil experiment's agent.

    Each episode resets normally, holds the pose through settling and raw
    measurement, then rests at neutral. Save tables after every completed
    trial and draw figures when the run ends.

    Args:
        config: The test's config: ``env_wrapper_config``,
            ``forces_topic``, ``pose_deg``, ``max_angle_deg``,
            ``settle_steps``, ``window_steps``, ``neutral_steps``,
            ``trials``, ``raw_log_path``, ``out_dir`` and ``test``, what
            ``test.json`` records.
        agents_config: FlowGames agents configuration.
        network_config: FlowGames network configuration.
    """
    # A terminal Ctrl-C hits the whole process group; the environment
    # drives this agent's exit through the run-done signal instead.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    env_wrapper_config: dict[str, Any] = config["env_wrapper_config"]
    (action_topic,) = env_wrapper_config["action_descriptions"]
    pose = dict(
        zip(JOINTS, (float(a) for a in config["pose_deg"]), strict=True)
    )
    trials = int(config["trials"])
    out_dir = Path(config["out_dir"])

    env = make_env(env_wrapper_config, agents_config, network_config)
    try:
        evaluator = pose_evaluator(
            env,
            action_topic=action_topic,
            forces_topic=config["forces_topic"],
            settle_steps=int(config["settle_steps"]),
            window_steps=int(config["window_steps"]),
            max_angle_deg=config["max_angle_deg"],
            neutral_steps=int(config["neutral_steps"]),
            readings=RawReadings(config["raw_log_path"]),
        )
        windows: list[np.ndarray] = []
        try:
            for trial in range(1, trials + 1):
                windows.append(evaluator.measure(pose))
                write_tables(out_dir, windows, config["test"])
                _log_trial(trial, trials, trial_summary(windows[-1]))
        except (
            IncompleteEpisodeError,
            FlowGamesRunDoneError,
            TimeoutError,
        ) as error:
            logger.warning(
                f"Repeatability stopped: {error}. "
                "Completed trials have been saved."
            )
        if windows:
            draw_report(out_dir)
            logger.info(f"[repeatability] Report saved to {out_dir}.")
    finally:
        try:
            env.finish_run()
        finally:
            env.close()


def _log_trial(trial: int, trials: int, summary: Mapping[str, float]) -> None:
    """One line per trial: its lift, drag and lift over drag."""
    logger.info(
        f"[repeatability] {trial}/{trials}: lift {summary['lift_mn']:.1f} mN, "
        f"drag {summary['drag_mn']:.1f} mN, L/D "
        f"{summary['lift_to_drag']:.2f} ± {summary['lift_to_drag_std']:.2f}, "
        f"from {summary['n_readings']:.0f} readings"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Regenerate repeatability figures from saved tables.

    Args:
        argv: The command line's arguments, without the program's name.

    Returns:
        0, the exit status.
    """
    parser = argparse.ArgumentParser(
        description="Regenerate repeatability figures from saved measurements."
    )
    parser.add_argument(
        "test_dir",
        type=Path,
        help="Report directory: <beacon run>/repeatability/<run>.",
    )
    args = parser.parse_args(argv)
    draw_report(args.test_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
