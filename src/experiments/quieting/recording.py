"""Goggles media and compact trajectory recording for quieting actors."""

from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np

from flowgames.sim_water_channel.quieting_config import sample_episode

from .artifacts import write_json
from .config import Study

SCOPE = "flowgames.experiments.quieting"


def log_pair(
    logger: gg.GogglesLogger,
    pair: dict[str, Any],
    step: int,
    prefix: str,
    cadence: float,
    *,
    save_images: bool = True,
    save_truth: bool = True,
) -> None:
    """Record a completed pair through the standard Goggles media API."""
    prefix = f"{prefix}/" if prefix else ""
    if save_images:
        if step == 1:
            logger.image(
                pair["previous"],
                step=0,
                name=f"{prefix}frame",
                async_mode=False,
            )
        logger.image(
            pair["current"], step=step, name=f"{prefix}frame", async_mode=False
        )
    if save_truth:
        logger.vector_field(
            pair["truth"], step=step, name=f"{prefix}truth", async_mode=False
        )
    logger.push(
        {
            name: (
                np.asarray(pair[name]).reshape(-1)
                if name == "modal_estimates"
                else pair[name]
            )
            for name in RECORDS
        },
        step=step,
        time=(step - 1) * cadence,
        async_mode=False,
    )


RECORDS = (
    "rms",
    "commands",
    "choice",
    "epe",
    "window_epe",
    "observed",
    "ideal_observed",
    "modal_estimates",
)


def record_episode(
    study: Study, job: dict[str, Any], pairs: Iterator[dict[str, Any]]
) -> None:
    """Persist causal pairs and mark completion after the horizon."""
    prefix = job.get("prefix", "")
    logger = gg.get_logger(
        __name__,
        scope=job["scope"],
        with_metrics=True,
        seed=job["seed"],
        method=job["method"],
        split=job.get("split", "evaluation"),
    )
    name = f"{prefix}/" if prefix else ""
    logger.artifact(
        asdict(sample_episode(study.task, job["seed"])),
        step=0,
        name=f"{name}episode",
        format="json",
        async_mode=False,
    )
    records: dict[str, list[Any]] = {key: [] for key in RECORDS}
    snapshots: dict[str, list[Any]] = {}
    numerics: dict[str, float] = {}
    count = 0
    for count, pair in enumerate(pairs, start=1):
        log_pair(
            logger,
            pair,
            count,
            prefix,
            study.task.cadence,
            save_images=job.get("save_images", True),
            save_truth=job.get("save_truth", True),
        )
        if job.get("trajectory", False):
            for key in RECORDS:
                records[key].append(pair[key])
            for key, value in pair["_snapshot"].items():
                snapshots.setdefault(key, []).append(value)
            numerics = pair["_numerics"] or numerics
    if count != study.task.intervals:
        raise RuntimeError(f"Incomplete quieting episode: {count} pairs")
    if job.get("trajectory", False):
        output = Path(job["output"])
        np.savez_compressed(
            output / "trajectory.npz",
            allow_pickle=False,
            **{k: np.asarray(v) for k, v in (records | snapshots).items()},
        )
        write_json(output / "recording.json", {"numerics": numerics})
    logger.artifact(
        {"pairs": count},
        step=count,
        name=f"{name}complete",
        format="json",
        async_mode=False,
    )
