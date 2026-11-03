r"""Execute one resolved setup-v0 replay configuration.

Spawned by :mod:`experiments.replay.setup_v0.run` in its own session
(see :mod:`experiments.shared.isolated_run`); everything here -- the
environment, its component processes, W&B -- runs in the child, so the
dispatcher can reap the whole tree as one process group.
"""

from __future__ import annotations

import os
import sys

import goggles as gg

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

from omegaconf import DictConfig, OmegaConf

from experiments.replay.setup_v0.build_config import (
    MOTOR_AGENT_ID,
    PROP_AGENT_ID,
    ReplaySpec,
    build_configs,
    spec_from_section,
)
from experiments.replay.setup_v0.configs.network import NETWORK_CONFIG
from experiments.replay.shared.launcher import run_replay, section_as_dict
from flowgames.logging import attach_console
from flowgames.utils import main_process_timestamp

progress = gg.get_logger(__name__, scope="flowgames.experiments")

EXPERIMENT_NAME: str = "replay_v0"

ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
SYNC_ACTIONS: bool = False
SYNC_OBS: bool = False

_N_PROPS: int = 3
_N_CYLINDER: int = 1


def run_from_config(cfg: DictConfig) -> None:
    """Run one replay session from a resolved configuration.

    Args:
        cfg: Fully resolved replay config (the dispatcher serialized it;
            same shape as the Hydra composition).
    """
    attach_console()
    prop_spec: ReplaySpec | None = spec_from_section(
        section_as_dict(cfg, "props"), expected_n=_N_PROPS, kind="props"
    )
    motor_spec: ReplaySpec | None = spec_from_section(
        section_as_dict(cfg, "motor"), expected_n=_N_CYLINDER, kind="motor"
    )

    n_episodes: int = int(cfg.get("n_episodes", 1))
    max_steps_per_episode: int = int(cfg.get("max_steps_per_episode", 1800))

    timestamp: str = main_process_timestamp(fmt="%Y%m%d_%H%M%S")
    training_run_name: str = f"replay_v0_{timestamp}"

    process_configs, env_config, launcher_fns, reward_fns, game = build_configs(
        prop_spec=prop_spec,
        motor_spec=motor_spec,
        n_episodes=n_episodes,
        max_steps_per_episode=max_steps_per_episode,
        training_run_name=training_run_name,
        experiment_name=EXPERIMENT_NAME,
    )

    progress.info(
        f"[replay_v0] prop={prop_spec is not None} "
        f"motor={motor_spec is not None} "
        f"episodes={n_episodes}"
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
            "has_prop": prop_spec is not None,
            "has_motor": motor_spec is not None,
            "prop_agent": PROP_AGENT_ID,
            "motor_agent": MOTOR_AGENT_ID,
        },
        log_tag="replay_v0",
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
