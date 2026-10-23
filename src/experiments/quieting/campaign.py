"""Verified campaign episodes using the shared rollout and Goggles recorder."""

from dataclasses import asdict
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np

from flowgames.logging import attach_console

from .artifacts import completed, digest, file_digest, write_json
from .collect import RECORDS, SCOPE, log_pair
from .episode import BASELINES, Experiment, sample_episode
from .imaging import PairEstimator
from .metrics import score


def run_episode(
    experiment: Experiment,
    method: str,
    seed: int,
    output: Path,
    run_identity: str,
    *,
    selector: PairEstimator | None = None,
    checkpoint: str | None = None,
    save_images: bool = False,
    save_fields: bool = False,
) -> dict[str, Any]:
    """Run or verify a complete episode, retaining campaign report artifacts.

    Goggles stores lossless images, metrics and metadata. Compact trajectory
    arrays and atomic completion hashes retain the original campaign's
    rescoring, checkpoint and paper-export contracts. Partial attempts are
    overwritten under the run identity already verified by the stage runner.
    """
    if method not in (*BASELINES, "window_oracle", "uncontrolled") and (
        selector is None or checkpoint is None
    ):
        raise ValueError(f"Missing image selector or checkpoint for {method}")
    identity = digest(
        [run_identity, seed, method, checkpoint, save_images, save_fields]
    )
    cached = completed(output, identity)
    if cached is not None:
        return cached
    output.mkdir(parents=True, exist_ok=True)
    # A retry replaces this episode's manifest; deterministic media names
    # overwrite the partial attempt's frames without duplicating events.
    (output / "log.jsonl").unlink(missing_ok=True)
    scope = f"{SCOPE}.episode.{seed}.{method}"
    logger = gg.get_logger(__name__, scope=scope, with_metrics=True)
    study = experiment.study
    records: dict[str, list[Any]] = {name: [] for name in RECORDS}
    snapshots: dict[str, list[Any]] = {}
    numerics: dict[str, float] = {}
    try:
        attach_console()
        gg.attach(gg.LocalStorageHandler(output), scopes=[scope])
        logger.artifact(
            asdict(sample_episode(study.task, seed)),
            step=0,
            name="episode",
            format="json",
            async_mode=False,
        )
        for step, pair in enumerate(
            experiment.rollout(
                method, seed, selector=selector, save_fields=save_fields
            ),
            start=1,
        ):
            log_pair(
                logger,
                pair,
                step,
                "",
                study.task.cadence,
                save_images=save_images,
                save_truth=False,
            )
            for name in RECORDS:
                records[name].append(pair[name])
            for name, value in pair["_snapshot"].items():
                snapshots.setdefault(name, []).append(value)
            numerics = pair["_numerics"] or numerics
    finally:
        gg.finish()
    arrays = {
        name: np.asarray(values)
        for name, values in (records | snapshots).items()
    }
    np.savez_compressed(output / "trajectory.npz", allow_pickle=False, **arrays)
    result = {
        "schema_version": 3,
        "identity": identity,
        "run_identity": run_identity,
        "checkpoint": checkpoint,
        "method": method,
        "episode": asdict(sample_episode(study.task, seed)),
        "numerics": numerics,
        "metrics": score(
            arrays["rms"],
            arrays["commands"],
            study.task.dt,
            np.asarray(study.controller.bounds),
            study.objective,
        ),
        "files": {
            str(path.relative_to(output)): file_digest(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "summary.json"
        },
    }
    write_json(output / "summary.json", result)
    return result
