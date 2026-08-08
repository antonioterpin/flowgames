"""Hydra entry point for vision-pipeline scaling setup-v0."""

from __future__ import annotations

import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from omegaconf import DictConfig

from experiments.shared.isolated_run import run_resolved_config
from experiments.vision_pipeline_scaling.setup_v0.configs.agents import (
    ENV_AGENT_RPC_PORT_ENV,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.network import (
    ENV_PORT_ENV,
    MOTOR_PORT_ENV,
    PROP_PORT_ENV,
    TORQUE_PORT_ENV,
    VISION_PORT_ENV,
)

_RUN_ONE_MODULE = "experiments.vision_pipeline_scaling.setup_v0.run_one"
_PORT_ENV_VARS = (
    ENV_PORT_ENV,
    PROP_PORT_ENV,
    MOTOR_PORT_ENV,
    VISION_PORT_ENV,
    TORQUE_PORT_ENV,
    ENV_AGENT_RPC_PORT_ENV,
)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one resolved vision-pipeline scaling configuration.

    Args:
        cfg: Hydra-composed vision-pipeline scaling configuration.
    """
    run_resolved_config(
        cfg,
        run_one_module=_RUN_ONE_MODULE,
        port_env_vars=_PORT_ENV_VARS,
        temp_prefix="vision_scaling_v0_",
    )


if __name__ == "__main__":
    main()
