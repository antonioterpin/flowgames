"""Hydra dispatcher for the setup-v0 viewer demo."""

from __future__ import annotations

import os

import goggles as gg

from flowgames.logging import attach_console

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import DictConfig, OmegaConf

from experiments.shared.isolated_run import run_resolved_config
from experiments.viewer_demo.setup_v0.components import (
    AGENT_RPC_PORT_ENV,
    APISQUEEN_PORT_ENV,
    ENV_PORT_ENV,
    MAXON_PORT_ENV,
    TORQUE_PORT_ENV,
    VISION_PORT_ENV,
)

progress = gg.get_logger(__name__, scope="flowgames.experiments")

_RUN_ONE_MODULE = "experiments.viewer_demo.setup_v0.run_one"
_PORT_ENV_VARS = (
    ENV_PORT_ENV,
    APISQUEEN_PORT_ENV,
    MAXON_PORT_ENV,
    VISION_PORT_ENV,
    TORQUE_PORT_ENV,
    AGENT_RPC_PORT_ENV,
)

# The demo child's ordered teardown (request_shutdown with its 30 s
# budget, the force-kill sweep, the goggles/W&B flush) must finish
# before the dispatcher escalates to SIGKILL, or a healthy Ctrl-C exit
# gets truncated mid-flush.
_TEARDOWN_GRACE_S = 60.0


def _is_multirun() -> bool:
    """Whether Hydra is executing this invocation as a sweep job."""
    return (
        HydraConfig.initialized() and HydraConfig.get().mode is RunMode.MULTIRUN
    )


def _has_finite_stop(cfg: DictConfig) -> bool:
    """Whether the resolved demo configuration must terminate on its own."""
    return cfg.get("timing_test") is not None or (
        cfg.get("n_episodes") is not None
        and cfg.get("max_steps_per_episode") is not None
    )


def _log_startup(cfg: DictConfig, *, multirun: bool) -> None:
    """Print startup guidance for a normal single run."""
    if multirun:
        return

    progress.info("[viewer-demo] starting setup-v0")
    if not _has_finite_stop(cfg):
        progress.info("[viewer-demo] press Ctrl-C to stop")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Dispatch one resolved viewer-demo configuration in isolation."""
    attach_console()
    multirun = _is_multirun()
    if multirun and cfg.get("max_steps_per_episode") is None:
        raise ValueError(
            "viewer-demo multiruns require a finite max_steps_per_episode."
        )
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Resolved viewer-demo config must be a dictionary.")
    child_cfg = DictConfig(resolved)
    child_cfg["_hydra_multirun"] = multirun
    _log_startup(child_cfg, multirun=multirun)
    run_resolved_config(
        child_cfg,
        run_one_module=_RUN_ONE_MODULE,
        port_env_vars=_PORT_ENV_VARS,
        temp_prefix="viewer_demo_v0_",
        grace_s=_TEARDOWN_GRACE_S,
    )


if __name__ == "__main__":
    main()
