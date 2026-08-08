"""Hydra entry point for vision-pipeline scaling setup-v0."""

from __future__ import annotations

import os
from typing import Any, cast

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.shared.sim_channel import maybe_start_channel
from experiments.vision_pipeline_scaling.setup_v0.run_one import run_one
from flowgames import settings


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one resolved vision-pipeline scaling configuration.

    Args:
        cfg: Hydra-composed config; ``cfg.solver.name`` selects the
            solver and ``cfg.solver`` holds its parameters.
    """
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    previous_rpc = os.environ.get("FLOWGAMES_CHANNEL_RPC")
    previous_setting = settings.CHANNEL_RPC
    channel = maybe_start_channel(config)
    try:
        run_one(config)
    finally:
        if channel is not None:
            channel.close()
        if previous_rpc is None:
            os.environ.pop("FLOWGAMES_CHANNEL_RPC", None)
        else:
            os.environ["FLOWGAMES_CHANNEL_RPC"] = previous_rpc
        settings.CHANNEL_RPC = previous_setting


if __name__ == "__main__":
    main()
