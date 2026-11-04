"""Hydra dispatcher for the setup-v1 viewer demo.

The committed motor table supplies the defaults. Override its values with
``motors.cylinder_sine_rpm=[100,150]`` and other Hydra expressions. Existing
flags such as ``--viewer`` and ``--cylinder-ids`` remain accepted. Sweeps
require a positive timing-test duration or finite episode and step counts.
"""

from __future__ import annotations

import os

import goggles as gg

from flowgames.logging import attach_console

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import hydra
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode
from omegaconf import DictConfig, OmegaConf

from experiments.shared.isolated_run import run_resolved_config
from experiments.viewer_demo.setup_v1.components import (
    AGENT_RPC_PORT_ENV,
    ENV_PORT_ENV,
    MYACTUATOR_PORT_ENV,
    VISION_PORT_ENV,
)

progress = gg.get_logger(__name__, scope="flowgames.experiments")

_RUN_ONE_MODULE = "experiments.viewer_demo.setup_v1.run_one"
_PORT_ENV_VARS = (
    ENV_PORT_ENV,
    MYACTUATOR_PORT_ENV,
    VISION_PORT_ENV,
    AGENT_RPC_PORT_ENV,
)


def register_config() -> None:
    """Register Hydra defaults using the existing, unchanged bench files."""
    ConfigStore.instance().store(
        name="viewer_demo_v1",
        node={
            "defaults": ["motors@motors", "_self_"],
            "viewer": False,
            "viewer_port": None,
            "cylinders": None,
            "cylinder_ids": None,
            "propeller_ids": None,
            "topic_hz": None,
            "ground_truth_flow": False,
            "log_full_s": None,
            "timing_test": None,
            "n_episodes": None,
            "max_steps_per_episode": None,
            "hydra": {
                "job": {"name": "viewer_demo_v1"},
                "run": {
                    "dir": (
                        "results/experiments/${hydra.job.name}/"
                        "${now:%Y-%m-%d_%H-%M-%S}"
                    )
                },
                "sweep": {
                    "dir": (
                        "results/experiments/${hydra.job.name}/"
                        "multirun_${now:%Y-%m-%d_%H-%M-%S}"
                    ),
                    "subdir": "${hydra.job.num}",
                },
            },
        },
    )


def _ids(text: str) -> list[int]:
    """Parse a comma-separated CAN ID list for a legacy CLI option."""
    try:
        return [int(part) for part in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated integer ids, got {text!r}"
        ) from exc


def legacy_overrides(argv: list[str]) -> list[str]:
    """Translate existing flags, leaving native Hydra arguments intact.

    Args:
        argv: Arguments after the module name.

    Returns:
        Hydra overrides followed by its remaining options and overrides.
    """
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name in ("viewer", "ground-truth-flow"):
        parser.add_argument(f"--{name}", action="store_const", const=True)
    parser.add_argument("--cylinders", type=int)
    for name in ("cylinder-ids", "propeller-ids"):
        parser.add_argument(f"--{name}", type=_ids)
    for name in ("topic-hz", "log-full-s", "timing-test"):
        parser.add_argument(f"--{name}", type=float)
    args, remaining = parser.parse_known_args(argv)
    return [
        f"{name}={json.dumps(value)}"
        for name, value in vars(args).items()
        if value is not None
    ] + remaining


def _is_multirun() -> bool:
    """Whether Hydra is executing a parameter sweep job."""
    return (
        HydraConfig.initialized() and HydraConfig.get().mode is RunMode.MULTIRUN
    )


def _positive_finite(value: Any) -> bool:
    """Whether a duration or count provides a positive finite bound."""
    return (
        value is not None and math.isfinite(float(value)) and float(value) > 0
    )


@hydra.main(
    version_base=None, config_path="configs", config_name="viewer_demo_v1"
)
def dispatch(cfg: DictConfig) -> None:
    """Resolve and isolate one demo job, refusing unbounded sweeps."""
    multirun = _is_multirun()
    bounded = _positive_finite(cfg.get("timing_test")) or (
        _positive_finite(cfg.get("n_episodes"))
        and _positive_finite(cfg.get("max_steps_per_episode"))
    )
    if multirun and not bounded:
        raise ValueError(
            "viewer-demo multiruns require a positive finite timing_test "
            "or finite n_episodes and max_steps_per_episode."
        )
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not isinstance(resolved, dict):
        raise TypeError("Resolved viewer-demo config must be a dictionary.")
    child_cfg = DictConfig(resolved)
    child_cfg["_hydra_multirun"] = multirun
    if HydraConfig.initialized():
        output = Path(HydraConfig.get().runtime.output_dir)
        child_cfg["_run_name"] = (
            f"{output.parent.name}_{output.name}" if multirun else output.name
        )
    if not multirun:
        progress.info("[viewer-demo] starting setup-v1")
        if not bounded:
            progress.info("[viewer-demo] press Ctrl-C to stop")
    run_resolved_config(
        child_cfg,
        run_one_module=_RUN_ONE_MODULE,
        port_env_vars=_PORT_ENV_VARS,
        temp_prefix="viewer_demo_v1_",
        grace_s=60.0,
    )


def main() -> None:
    """Run Hydra with both native overrides and the established CLI flags."""
    attach_console()
    register_config()
    sys.argv[1:] = legacy_overrides(sys.argv[1:])
    dispatch()


if __name__ == "__main__":
    main()
