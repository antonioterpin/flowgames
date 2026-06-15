r"""Hydra entry point for the replay experiment (setup_v0).

Loads a pre-recorded action sequence from a file and replays it on
setup_v0 hardware (3 Apisqueen propellers + 1 Maxon EPOS2 cylinder).
One :func:`launch_replay_agent` per active actuator topic streams
commands from its own trajectory file.
"""

from __future__ import annotations

import os

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from omegaconf import DictConfig

from experiments.common.replay.launcher import run_replay, section_as_dict
from experiments.setup_v0.replay.build_config import (
    MOTOR_AGENT_ID,
    PROP_AGENT_ID,
    ReplaySpec,
    build_configs,
    spec_from_section,
)
from experiments.setup_v0.replay.configs.network import NETWORK_CONFIG
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "replay_v0"

ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
SYNC_ACTIONS: bool = False
SYNC_OBS: bool = False

_N_PROPS: int = 3
_N_CYLINDER: int = 1


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run one replay session."""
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

    print(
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


if __name__ == "__main__":
    main()
