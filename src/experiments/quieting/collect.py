"""Persist quieting data with Goggles' existing local storage handler."""

from dataclasses import asdict
from pathlib import Path

import goggles as gg

from flowgames.logging import attach_console

from .config import Study
from .episode import Experiment, sample_episode

SCOPE = "flowgames.experiments.quieting"


def collect(
    study: Study,
    output: Path,
    *,
    splits: tuple[str, ...] = ("train", "validation"),
) -> None:
    """Write lossless frames, exact flow labels and per-pair diagnostics.

    Goggles owns serialization and filenames. Each episode has a separate
    scope so its step counter starts at zero. A fresh directory is required
    to prevent mixing configurations or overwriting existing data.
    """
    if (
        not splits
        or len(set(splits)) != len(splits)
        or not set(splits) <= study.splits.keys()
    ):
        raise ValueError("Select distinct configured collection splits")
    output.mkdir(parents=True, exist_ok=False)
    handler_name = f"quieting:{output.resolve()}"
    try:
        attach_console()
        gg.attach(
            gg.LocalStorageHandler(output, name=handler_name), scopes=[SCOPE]
        )
        logger = gg.get_logger(__name__, scope=SCOPE, with_metrics=True)
        logger.artifact(
            {
                "schema_version": 1,
                "study": asdict(study),
                "collect_splits": list(splits),
            },
            step=0,
            name="config",
            format="json",
            async_mode=False,
        )
        experiment = Experiment(study)
        for split in splits:
            for seed in study.splits[split]:
                for method in study.teachers:
                    _collect_episode(experiment, split, seed, method)
    finally:
        # Goggles drains the client and waits for its host to finalize files.
        gg.finish()


def _collect_episode(
    experiment: Experiment, split: str, seed: int, method: str
) -> None:
    prefix = f"{split}/{seed}-{method}"
    logger = gg.get_logger(
        __name__,
        scope=f"{SCOPE}.{split}.{seed}.{method}",
        with_metrics=True,
        split=split,
        seed=seed,
        method=method,
    )
    study = experiment.study
    logger.artifact(
        asdict(sample_episode(study.task, seed)),
        step=0,
        name=f"{prefix}/episode",
        format="json",
        async_mode=False,
    )
    for step, pair in enumerate(experiment.rollout(method, seed), start=1):
        if step == 1:
            logger.image(
                pair["previous"],
                step=0,
                name=f"{prefix}/frame",
                async_mode=False,
            )
        logger.image(
            pair["current"],
            step=step,
            name=f"{prefix}/frame",
            async_mode=False,
        )
        logger.vector_field(
            pair["truth"],
            step=step,
            name=f"{prefix}/truth",
            async_mode=False,
        )
        logger.push(
            {
                k: v
                for k, v in pair.items()
                if k not in {"previous", "current", "truth"}
            },
            step=step,
            time=(step - 1) * study.task.cadence,
            async_mode=False,
        )
    logger.artifact(
        {"pairs": study.task.intervals},
        step=study.task.intervals,
        name=f"{prefix}/complete",
        format="json",
        async_mode=False,
    )
