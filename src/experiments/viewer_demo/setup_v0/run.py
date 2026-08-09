"""Hydra dispatcher for the setup-v0 viewer demo."""

from __future__ import annotations

import os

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

_RUN_ONE_MODULE = "experiments.viewer_demo.setup_v0.run_one"
_PORT_ENV_VARS = (
    ENV_PORT_ENV,
    APISQUEEN_PORT_ENV,
    MAXON_PORT_ENV,
    VISION_PORT_ENV,
    TORQUE_PORT_ENV,
    AGENT_RPC_PORT_ENV,
)


def _is_multirun() -> bool:
    """Whether Hydra is executing this invocation as a sweep job."""
    return (
        HydraConfig.initialized() and HydraConfig.get().mode is RunMode.MULTIRUN
    )


def _multirun_job_number() -> int:
    """Return Hydra's zero-based job number as a user-facing index."""
    return int(HydraConfig.get().job.num) + 1


def _has_finite_stop(cfg: DictConfig) -> bool:
    """Whether the resolved demo configuration must terminate on its own."""
    return cfg.get("timing_test") is not None or (
        cfg.get("n_episodes") is not None
        and cfg.get("max_steps_per_episode") is not None
    )


def _print_startup(cfg: DictConfig, *, multirun: bool) -> None:
    """Print concise progress before the isolated child starts."""
    if not multirun:
        print("[viewer-demo] starting setup-v0", flush=True)
        if not _has_finite_stop(cfg):
            print("[viewer-demo] press Ctrl-C to stop", flush=True)
        return

    axes: list[str] = []
    configured_shape = cfg.get("image_shape")
    if configured_shape is not None:
        axes.append(f"image_shape={int(configured_shape)}")
    configured_hz = cfg.get("topic_hz")
    if configured_hz is not None:
        axes.append(f"topic_hz={format(float(configured_hz), 'g')}")
    axes.append(f"vision_mode={cfg['vision_mode']}")
    print(
        f"[viewer-demo] sweep job {_multirun_job_number()}: {' '.join(axes)}",
        flush=True,
    )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Dispatch one resolved viewer-demo configuration in isolation."""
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
    _print_startup(child_cfg, multirun=multirun)
    run_resolved_config(
        child_cfg,
        run_one_module=_RUN_ONE_MODULE,
        port_env_vars=_PORT_ENV_VARS,
        temp_prefix="viewer_demo_v0_",
    )


if __name__ == "__main__":
    main()
