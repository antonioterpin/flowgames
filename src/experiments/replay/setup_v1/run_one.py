r"""Execute one resolved setup-v1 replay configuration.

Spawned by :mod:`experiments.replay.setup_v1.run` in its own session
(see :mod:`experiments.shared.isolated_run`); everything here -- the
environment, its component processes, W&B -- runs in the child, so the
dispatcher can reap the whole tree as one process group.
"""

from __future__ import annotations

import os
import sys
from typing import Any, cast

import goggles as gg

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

from omegaconf import DictConfig, OmegaConf

from experiments.replay.setup_v1.build_config import (
    REPLAY_AGENT_ID,
    ReplaySpec,
    build_configs,
    resolve_spec,
)
from experiments.replay.setup_v1.configs.network import NETWORK_CONFIG
from experiments.replay.shared.launcher import run_replay
from flowgames.logging import attach_console
from flowgames.utils import main_process_timestamp

progress = gg.get_logger(__name__, scope="flowgames.experiments")

EXPERIMENT_NAME: str = "replay_v1"

ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
SYNC_ACTIONS: bool = False
SYNC_OBS: bool = False


def run_from_config(cfg: DictConfig) -> None:
    """Run one replay session from a resolved configuration.

    Args:
        cfg: Fully resolved replay config (the dispatcher serialized it;
            same shape as the Hydra composition).
    """
    attach_console()
    spec_cfg = cast(
        "dict[str, Any]", OmegaConf.to_container(cfg.spec, resolve=True)
    )
    rate_hz_raw = spec_cfg.get("rate_hz")
    spec: ReplaySpec = resolve_spec(
        motors=list(spec_cfg["motors"]),
        trajectory_path=str(spec_cfg["trajectory_path"]),
        rate_hz=float(rate_hz_raw) if rate_hz_raw is not None else None,
        on_exhausted=str(spec_cfg.get("on_exhausted", "stop")),
    )

    n_episodes: int = int(cfg.get("n_episodes", 1))
    max_steps_per_episode: int = int(cfg.get("max_steps_per_episode", 1800))

    timestamp: str = main_process_timestamp(fmt="%Y%m%d_%H%M%S")
    training_run_name: str = f"replay_v1_{timestamp}"

    process_configs, env_config, launcher_fns, reward_fns, game = build_configs(
        spec=spec,
        n_episodes=n_episodes,
        max_steps_per_episode=max_steps_per_episode,
        training_run_name=training_run_name,
        experiment_name=EXPERIMENT_NAME,
    )

    progress.info(
        f"[replay_v1] motors={spec.layout.n_motors} "
        f"rate_hz={spec.rate_hz} episodes={n_episodes}"
    )

    run_replay(
        experiment_name=EXPERIMENT_NAME,
        training_run_name=training_run_name,
        network_config=NETWORK_CONFIG,
        env_agent_rpc_port=ENV_AGENT_RPC_PORT,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        sync_actions=SYNC_ACTIONS,
        sync_obs=SYNC_OBS,
        process_configs=process_configs,
        env_config=env_config,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
        game=game,
        wandb_extras={
            "n_motors": spec.layout.n_motors,
            "motor_ids": list(spec.layout.motor_ids),
            "rate_hz": spec.rate_hz,
            "on_exhausted": spec.on_exhausted,
            "replay_agent": REPLAY_AGENT_ID,
        },
        log_tag="replay_v1",
    )


def run_config_file(config_path: str) -> None:
    """Load and execute one fully resolved YAML configuration.

    Args:
        config_path: Path to the YAML the dispatcher serialized.
    """
    cfg = OmegaConf.load(config_path)
    if not isinstance(cfg, DictConfig):
        raise TypeError("Resolved replay config must be a mapping.")
    run_from_config(cfg)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    run_config_file(sys.argv[1])
