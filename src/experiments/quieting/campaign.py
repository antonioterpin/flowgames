"""Verified campaign episodes using the shared rollout and Goggles recorder."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np

from flowgames.logging import attach_console
from flowgames.sim_water_channel.quieting_config import sample_episode

from .artifacts import completed, digest, file_digest, write_json
from .config import Study
from .episode import BASELINES
from .metrics import score
from .recording import SCOPE
from .runtime import run_jobs


def run_episode(
    study: Study,
    method: str,
    seed: int,
    output: Path,
    run_identity: str,
    *,
    selector: Path | None = None,
    checkpoint: str | None = None,
    save_images: bool = False,
    save_fields: bool = False,
) -> dict[str, Any]:
    """Run or verify a complete episode and save campaign report artifacts.

    Goggles stores lossless images, metrics and metadata. Compact trajectory
    arrays support rescoring, and completion hashes validate episode reuse.
    Partial attempts are overwritten under the run identity already verified
    by the stage runner.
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
    (output / "recording.json").unlink(missing_ok=True)
    scope = f"{SCOPE}.episode.{seed}.{method}"
    try:
        attach_console()
        gg.attach(gg.LocalStorageHandler(output), scopes=[scope])
        run_jobs(
            study,
            [
                {
                    "seed": seed,
                    "method": method,
                    "output": str(output.resolve()),
                    "scope": scope,
                    "trajectory": True,
                    "save_images": save_images,
                    "save_truth": False,
                    "save_fields": save_fields,
                    "selector": str(selector.resolve()) if selector else None,
                    "checkpoint": checkpoint,
                }
            ],
        )
    finally:
        gg.finish()
    recording = output / "recording.json"
    numerics = json.loads(recording.read_text())["numerics"]
    recording.unlink()
    with np.load(output / "trajectory.npz") as data:
        arrays = {key: data[key] for key in ("rms", "commands")}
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
