r"""Hydra entry point for the replay experiment (setup_v1).

Loads a pre-recorded action sequence and replays it on the shared
MyActuator CAN bus. One :func:`launch_replay_agent` streams commands
to every configured motor at once, keyed by CAN id.
"""

from __future__ import annotations

import os
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from omegaconf import DictConfig, OmegaConf

from experiments.replay.common.launcher import run_replay
from experiments.replay.setup_v1.build_config import (
    REPLAY_AGENT_ID,
    ReplaySpec,
    build_configs,
    resolve_spec,
)
from experiments.replay.setup_v1.configs.network import NETWORK_CONFIG
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "replay_v1"

ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
SYNC_ACTIONS: bool = False
SYNC_OBS: bool = False


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one replay session."""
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

    print(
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


if __name__ == "__main__":
    main()
