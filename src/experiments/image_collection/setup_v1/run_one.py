"""Run image collection using the shared experiment lifecycle."""

from __future__ import annotations

import os
import runpy
import sys
import uuid
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import goggles as gg
from omegaconf import DictConfig, OmegaConf

from experiments.image_collection.setup_v1.build_config import (
    EXPERIMENT,
    build_configs,
)
from experiments.image_collection.setup_v1.generate_trajectory import (
    prepare_experiment,
)
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from flowgames.environment.assemble import preflight_ports
from flowgames.logging import attach_console


def export_recording(
    results: Path, trajectory: Path, motor_config: dict[str, Any]
) -> Path:
    """Use the checkout's existing exporter after Goggles has finalized.

    Args:
        results: This run's local Goggles directory.
        trajectory: NPZ used by the replay agent.
        motor_config: Executed actuator configuration, including RPM scales.

    Returns:
        The completed dataset ZIP path.
    """
    script = (
        Path(__file__).resolve().parents[4] / "scripts/export_viewer_dataset.py"
    )
    exporter = runpy.run_path(str(script))["export_image_collection"]
    return exporter(results, trajectory, motor_config)


def run_from_config(cfg: DictConfig) -> None:
    """Prepare trajectories and logging, then run the shared episode lifecycle.

    Port checks and trajectory validation complete before components launch.
    A unique run directory stores the requested and assembled configurations
    alongside local logs.

    Args:
        cfg: Resolved image collection configuration.

    Raises:
        ValueError: If the logging mode, trajectory or execution settings are
            invalid.
        OSError: If trajectory files or the run directory cannot be written.
        SystemExit: If a required port is already in use.
    """
    config = cast(
        dict[str, Any],
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
    )
    mode = config["logging"]["wandb_mode"]
    if mode not in (None, "online", "offline", "disabled"):
        raise ValueError("wandb_mode must be null, online, offline or disabled")
    if mode is not None:
        os.environ["WANDB_MODE"] = mode
    os.environ.setdefault("WANDB_SILENT", "true")
    run_name = (
        f"{EXPERIMENT}_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    )
    prepare_experiment(config)
    built = build_configs(config, run_name)
    preflight_ports(built.pop("ports"))
    results = (
        Path(config["logging"]["results_root"]).expanduser().resolve()
        / "runs"
        / run_name
    )
    results.mkdir(parents=True, exist_ok=False)
    os.environ.setdefault("WANDB_DIR", str(results))
    # The lifecycle mutates env_config, including inserting these W&B extras.
    snapshot = deepcopy(
        {
            "requested": config,
            "process_configs": built["process_configs"],
            "env_config": built["env_config"],
        }
    )
    OmegaConf.save(OmegaConf.create(snapshot), results / "config.yaml")
    attach_console(scopes=["flowgames", "experiments"])
    gg.attach(
        gg.LocalStorageHandler(path=results, name="jsonl"),
        scopes=["flowgames", "experiments"],
    )
    print(f"[{EXPERIMENT}] Local logs: {results}")
    run_flowgames_experiment(
        experiment_name=EXPERIMENT,
        training_run_name=run_name,
        wandb_extras={
            "results_dir": str(results),
            "collection_config": snapshot,
        },
        log_tag=EXPERIMENT,
        **built,
    )
    # The shared lifecycle finalizes Goggles before returning. Export only
    # afterwards, so local PNGs and JSONL events have finished flushing.
    dataset = export_recording(
        results,
        Path(config["replay"]["trajectory_path"]),
        built["process_configs"]["myactuator"]["config"],
    )
    print(f"[{EXPERIMENT}] Dataset: {dataset}")


def run_config_file(path: str) -> None:
    """Read the isolated dispatcher's configuration and execute one run.

    Args:
        path: YAML configuration file written by the dispatcher.

    Raises:
        TypeError: If the configuration is not a mapping.
        ValueError: If experiment settings fail validation.
        OSError: If configuration, trajectory or log files cannot be accessed.
        SystemExit: If a required port is already in use.
    """
    cfg = OmegaConf.load(path)
    if not isinstance(cfg, DictConfig):
        raise TypeError("Image collection config must be a mapping")
    run_from_config(cfg)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    run_config_file(sys.argv[1])
