"""Goggles image pairs, physical diagnostics and actor measurements."""

from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np

from flowgames.sim_water_channel.quieting_config import sample_episode

from .config import Study
from .storage import read_events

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


def read_trajectory(root: Path) -> dict[str, Any]:
    """Reconstruct per-pair arrays from the Goggles metric events."""
    events = [
        event
        for event in read_events(root)
        if event["kind"] == "metric" and "rms" in event["payload"]
    ]
    if [event["step"] for event in events] != list(range(1, len(events) + 1)):
        raise ValueError(f"Missing or duplicated quieting pairs: {root}")
    data = {
        key: np.asarray([event["payload"][key] for event in events])
        for key in RECORDS
    }
    data["modal_estimates"] = data["modal_estimates"].reshape(-1, 3, 2)
    return data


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
        snapshot = pair["_snapshot"]
        if snapshot:
            for image in ("previous", "current"):
                logger.image(
                    pair[image],
                    step=count,
                    name=f"snapshot/{image}",
                    async_mode=False,
                )
            for field in ("truth", "velocity"):
                logger.vector_field(
                    snapshot[field],
                    step=count,
                    name=f"snapshot/{field}",
                    async_mode=False,
                )
            for index, estimate in enumerate(snapshot["estimates"]):
                logger.vector_field(
                    estimate,
                    step=count,
                    name=f"snapshot/estimate{index}",
                    async_mode=False,
                )
        numerics = pair["_numerics"] or numerics
    if count != study.task.intervals:
        raise RuntimeError(f"Incomplete quieting episode: {count} pairs")
    logger.artifact(
        {"pairs": count, "numerics": numerics},
        step=count,
        name=f"{name}complete",
        format="json",
        async_mode=False,
    )
