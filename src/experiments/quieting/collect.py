"""Persist quieting data with Goggles' existing local storage handler."""

from dataclasses import asdict
from pathlib import Path

import goggles as gg

from flowgames.logging import attach_console

from .config import Study
from .recording import SCOPE
from .runtime import run_jobs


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
        jobs = [
            {
                "seed": seed,
                "method": method,
                "split": split,
                "prefix": f"{split}/{seed}-{method}",
                "output": str(output.resolve()),
                "scope": f"{SCOPE}.{split}.{seed}.{method}",
            }
            for split in splits
            for seed in study.splits[split]
            for method in study.teachers
        ]
        run_jobs(study, jobs)
    finally:
        # Goggles drains the client and waits for its host to finalize files.
        gg.finish()
    for job in jobs:
        marker = (
            output
            / "artifacts"
            / job["prefix"]
            / f"complete_{study.task.intervals}.json"
        )
        if not marker.is_file():
            raise RuntimeError(
                f"Quieting episode did not finish: {job['prefix']}"
            )
