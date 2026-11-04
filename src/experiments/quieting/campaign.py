"""Run and verify campaign episodes."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import goggles as gg
import numpy as np

from flowgames.logging import attach_console
from flowgames.sim_water_channel.quieting_config import sample_episode

from .artifacts import completed, digest, file_digest
from .config import Study
from .episode import BASELINES
from .metrics import score
from .recording import SCOPE, read_trajectory
from .runtime import run_jobs
from .storage import read_artifact, read_events


@contextmanager
def local_logging(root: Path, scope: str) -> Iterator[gg.GogglesLogger]:
    """Configure a local recording boundary owned by a campaign driver.

    Args:
        root: Destination selected by the driver.
        scope: Event tree to record.

    Yields:
        Logger for the configured scope. Flush pending events before the
        next stage reads its output. Producers receive this logger
        and do not configure or shut down handlers themselves.
    """
    handler_name = f"quieting:{root.resolve()}"
    try:
        attach_console()
        gg.attach(
            gg.LocalStorageHandler(root, name=handler_name),
            scopes=[scope],
        )
        try:
            yield gg.get_logger(__name__, scope=scope, with_metrics=True)
        finally:
            gg.detach(handler_name, scope)
    finally:
        gg.finish()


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

    Completion hashes validate the event stream and its referenced media
    before episode reuse.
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
    (output / "artifacts/summary_0.json").unlink(missing_ok=True)
    scope = f"{SCOPE}.episode.{seed}.{method}"
    with local_logging(output, scope):
        run_jobs(
            study,
            [
                {
                    "seed": seed,
                    "method": method,
                    "output": str(output.resolve()),
                    "scope": scope,
                    "save_images": save_images,
                    "save_truth": False,
                    "save_fields": save_fields,
                    "selector": str(selector.resolve()) if selector else None,
                    "checkpoint": checkpoint,
                }
            ],
        )
    recording = read_artifact(output, "complete")
    if recording["pairs"] != study.task.intervals:
        raise ValueError(f"Incomplete quieting episode: {output}")
    arrays = read_trajectory(output)
    result = {
        "schema_version": 4,
        "identity": identity,
        "run_identity": run_identity,
        "checkpoint": checkpoint,
        "method": method,
        "episode": asdict(sample_episode(study.task, seed)),
        "numerics": recording["numerics"],
        "metrics": score(
            arrays["rms"],
            arrays["commands"],
            study.task.dt,
            np.asarray(study.controller.bounds),
            study.objective,
        ),
        "events": digest(read_events(output)),
        "files": {
            str(path.relative_to(output)): file_digest(path)
            for path in sorted(output.rglob("*"))
            if path.is_file() and path.name != "log.jsonl"
        },
    }
    with local_logging(output, f"{SCOPE}.metadata") as logger:
        logger.artifact(
            result, step=0, name="summary", format="json", async_mode=False
        )
    return result
