r"""Plot an rl_quieting run from what its output folder stored.

A run with ``storage.enabled`` leaves ``log.jsonl`` (every metric,
including the reward each step and the reset baseline), the camera pairs
under ``images/`` and the flow fields under ``vector_fields/``
(:func:`experiments.rl_quieting.setup_v1.run.attach_run_storage`). This
script draws, into ``<run>/plots/`` by default:

- ``rewards.png``: the reward at each step, per episode, with its running
  average and the episode's mean, against seconds into the episode;
- ``flow_episode<N>.png``: flow snapshots across episode N -- the camera
  frame nearest in time, the flow's speed as a colour map and its
  direction as arrows, with the reward region drawn on top.

Usage:

.. code-block:: console

    $ uv run python -m experiments.rl_quieting.setup_v1.plot \
        results/experiments/rl_quieting/<run>
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from omegaconf import OmegaConf
from PIL import Image

__all__ = [
    "RunLog",
    "load_run",
    "main",
    "plot_flow_snapshots",
    "plot_rewards",
]

_EPISODE_SCOPE = re.compile(r"^flowgames\.episode(\d+)\.(.+)$")
_REFERENCE_KEY = "data_collection/flow_reward_reference"


@dataclass
class Sample:
    """One stored value at a time into its episode.

    Attributes:
        t: Seconds since the episode started.
        value: A scalar, or a file path relative to the run folder.
    """

    t: float
    value: Any


@dataclass
class RunLog:
    """What a run folder stored, grouped by episode.

    Attributes:
        root: The run folder.
        rewards: Per episode, the agent's reward at each step.
        references: The reset baselines, in reset order.
        flows: Per episode, the stored flow-field files.
        images: Per episode, the stored first frames of each camera pair.
        boxes: The reward region's normalized ``(x0, y0, x1, y1)`` boxes;
            empty means the whole image.
    """

    root: Path
    rewards: dict[int, list[Sample]] = field(default_factory=dict)
    references: list[float] = field(default_factory=list)
    flows: dict[int, list[Sample]] = field(default_factory=dict)
    images: dict[int, list[Sample]] = field(default_factory=dict)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)


def _event_time(event: dict[str, Any]) -> float | None:
    """Seconds into the episode an event was logged at, if recorded.

    Args:
        event: One ``log.jsonl`` record.

    Returns:
        The episode-relative time, or ``None``.
    """
    step = event.get("extra.custom_step")
    if isinstance(step, dict) and "time" in step:
        return float(step["time"])
    return None


def _region_boxes(root: Path) -> list[tuple[float, float, float, float]]:
    """The reward region the run was configured with.

    Args:
        root: The run folder (Hydra writes ``.hydra/config.yaml``).

    Returns:
        The region's boxes; empty when the config is missing or whole-image.
    """
    config_path = root / ".hydra" / "config.yaml"
    if not config_path.is_file():
        return []
    config = OmegaConf.load(config_path)
    boxes = OmegaConf.select(config, "region.boxes", default=None) or []
    return [tuple(float(c) for c in box) for box in boxes]  # type: ignore[misc]


def load_run(root: str | Path, *, agent_id: str = "agent0") -> RunLog:
    """Read a run folder's ``log.jsonl`` and region.

    Args:
        root: The run folder.
        agent_id: The agent whose reward to read.

    Returns:
        The run's rewards, baselines and stored payloads by episode.

    Raises:
        FileNotFoundError: If the folder has no ``log.jsonl`` (the run had
            storage off).
    """
    root = Path(root)
    log_path = root / "log.jsonl"
    if not log_path.is_file():
        raise FileNotFoundError(
            f"No log.jsonl in {root}; was the run started with "
            "storage.enabled=true?"
        )
    rewards: dict[int, list[Sample]] = defaultdict(list)
    flows: dict[int, list[Sample]] = defaultdict(list)
    images: dict[int, list[Sample]] = defaultdict(list)
    references: list[float] = []
    reward_key = f"{agent_id}/reward"
    with log_path.open() as log:
        for line in log:
            event = json.loads(line)
            kind = event.get("kind")
            payload = event.get("payload")
            if kind == "metric" and isinstance(payload, dict):
                if _REFERENCE_KEY in payload:
                    references.append(float(payload[_REFERENCE_KEY]))
            match = _EPISODE_SCOPE.match(str(event.get("scope", "")))
            t = _event_time(event)
            if match is None or t is None:
                continue
            episode, node = int(match.group(1)), match.group(2)
            if (
                kind == "metric"
                and node == agent_id
                and isinstance(payload, dict)
                and reward_key in payload
            ):
                rewards[episode].append(Sample(t, float(payload[reward_key])))
            elif kind == "vector_field" and str(
                event.get("extra.name", "")
            ).endswith("/flow"):
                flows[episode].append(Sample(t, str(payload)))
            elif kind == "image" and str(event.get("extra.name", "")).endswith(
                "/image1"
            ):
                images[episode].append(Sample(t, str(payload)))
    return RunLog(
        root=root,
        rewards=dict(rewards),
        references=references,
        flows=dict(flows),
        images=dict(images),
        boxes=_region_boxes(root),
    )


def plot_rewards(run: RunLog, path: str | Path) -> None:
    """Plot the reward of every step, one curve per episode.

    Args:
        run: The loaded run.
        path: The PNG to write.

    Raises:
        ValueError: If the run logged no reward.
    """
    if not run.rewards:
        raise ValueError(f"No rewards were logged in {run.root}.")
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for episode in sorted(run.rewards):
        samples = sorted(run.rewards[episode], key=lambda s: s.t)
        t = np.array([s.t for s in samples])
        r = np.array([s.value for s in samples])
        running = np.cumsum(r) / np.arange(1, len(r) + 1)
        (line,) = ax.plot(
            t, r, lw=0.8, alpha=0.5, label=f"episode {episode} reward"
        )
        ax.plot(
            t,
            running,
            lw=2.0,
            color=line.get_color(),
            label=f"episode {episode} running mean ({r.mean():+.4f})",
        )
    ax.axhline(0.0, color="0.5", lw=0.8, ls="--")
    ax.set_xlabel("time into episode [s]")
    ax.set_ylabel("reward")
    title = "Reward per step"
    if run.references:
        refs = ", ".join(f"{v:.4g}" for v in run.references)
        title += f" (reset baselines: {refs})"
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _nearest(samples: Sequence[Sample], t: float) -> Sample | None:
    """The sample logged closest in time to ``t``.

    Args:
        samples: Candidate samples.
        t: Episode-relative time.

    Returns:
        The nearest sample, or ``None`` when there are none.
    """
    if not samples:
        return None
    return min(samples, key=lambda s: abs(s.t - t))


def plot_flow_snapshots(
    run: RunLog, episode: int, path: str | Path, *, count: int = 6
) -> None:
    """Plot ``count`` flow fields spread across one episode.

    Each panel puts the camera frame nearest in time underneath, the flow
    speed on top as a translucent colour map, the flow direction as
    arrows, and the reward region as red boxes. Image and flow share
    normalized coordinates, as the region boxes do.

    Args:
        run: The loaded run.
        episode: The episode to plot.
        path: The PNG to write.
        count: How many snapshots, evenly spread over the stored fields.

    Raises:
        ValueError: If the episode stored no flow field.
    """
    flows = sorted(run.flows.get(episode, []), key=lambda s: s.t)
    if not flows:
        raise ValueError(f"Episode {episode} stored no flow field.")
    picks = [
        flows[int(i)]
        for i in np.unique(np.linspace(0, len(flows) - 1, count).round())
    ]
    fields = [np.load(run.root / sample.value) for sample in picks]
    vmax = max(float(np.hypot(f[..., 0], f[..., 1]).max()) for f in fields)
    vmax = vmax if vmax > 0 else 1.0
    cols = min(3, len(picks))
    rows = int(np.ceil(len(picks) / cols))
    fig, axes = plt.subplots(
        rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False
    )
    image = None
    for ax, sample, flow in zip(axes.flat, picks, fields, strict=False):
        frame = _nearest(run.images.get(episode, []), sample.t)
        if frame is not None:
            ax.imshow(
                np.asarray(Image.open(run.root / frame.value)),
                cmap="gray",
                extent=(0.0, 1.0, 1.0, 0.0),
            )
        speed = np.hypot(flow[..., 0], flow[..., 1])
        image = ax.imshow(
            speed,
            cmap="viridis",
            vmin=0.0,
            vmax=vmax,
            alpha=0.55 if frame is not None else 1.0,
            extent=(0.0, 1.0, 1.0, 0.0),
            interpolation="nearest",
        )
        height, width = speed.shape
        x = (np.arange(width) + 0.5) / width
        y = (np.arange(height) + 0.5) / height
        # Image rows grow downwards, as the flow's v component does.
        ax.quiver(
            *np.meshgrid(x, y),
            flow[..., 0],
            -flow[..., 1],
            color="white",
            scale=vmax * max(height, width) * 1.2,
        )
        for x0, y0, x1, y1 in run.boxes:
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor="red",
                    lw=2,
                )
            )
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(1.0, 0.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"t = {sample.t:.1f} s")
    for ax in list(axes.flat)[len(picks) :]:
        ax.axis("off")
    if image is not None:
        fig.colorbar(
            image, ax=axes, shrink=0.8, label="flow speed [px / frame]"
        )
    fig.suptitle(f"Episode {episode}: flow speed and direction")
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> list[Path]:
    """Write the reward and flow plots of a run folder.

    Args:
        argv: Command-line arguments (defaults to ``sys.argv``).

    Returns:
        The written plot files.
    """
    parser = argparse.ArgumentParser(
        description="Plot an rl_quieting run from its output folder."
    )
    parser.add_argument("run_dir", type=Path, help="the run's output folder")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write the plots (default: <run_dir>/plots)",
    )
    parser.add_argument(
        "--snapshots",
        type=int,
        default=6,
        help="flow snapshots per episode (default: 6)",
    )
    args = parser.parse_args(argv)
    run = load_run(args.run_dir)
    out = args.out or args.run_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    if run.rewards:
        written.append(out / "rewards.png")
        plot_rewards(run, written[-1])
    for episode in sorted(run.flows):
        written.append(out / f"flow_episode{episode}.png")
        plot_flow_snapshots(
            run, episode, written[-1], count=max(1, args.snapshots)
        )
    for path in written:
        print(path)
    return written


if __name__ == "__main__":
    main()
