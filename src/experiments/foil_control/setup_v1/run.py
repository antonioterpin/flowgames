r"""Hydra entry point for the foil_control experiment (setup_v1).

The agent is selected with the ``agent=`` group: each preset in
``configs/agent/`` names its agent's type and settings.

Usage:

.. code-block:: console

    $ uv run python -m experiments.foil_control.setup_v1.run agent=oracle
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_QUIET"] = "true"

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from experiments.foil_control.setup_v1.build_config import build_env_config
from experiments.foil_control.setup_v1.configs.agents import (
    build_agents_config,
    build_beacon_agent_config,
    build_dreamer_agent_config,
    build_pose_oracle_config,
    build_ppo_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import NETWORK_CONFIG
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import reward_fns
from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.sim_channel import maybe_start_channel
from flowgames.agents.types import AgentsConfig
from flowgames.utils import main_process_timestamp

EXPERIMENT_NAME: str = "foil_control"
_LOG_TAG: str = "foil_control"

# The pose oracle's per-episode summary, in the run's output folder.
ORACLE_SUMMARY: str = "oracle_episodes.jsonl"

# The beacon preset's keys that set up the run; the rest go to BEACON.
_BEACON_RUN_KEYS: frozenset[str] = frozenset(
    {"type", "max_episodes", "settle_s", "window_s", "wall_limit_mm"}
)


@dataclass(frozen=True)
class FoilRun:
    """Everything a foil_control run hands the environment.

    Attributes:
        training_run_name: The run's name, its agent and start time.
        process_configs: The foil, the load cell and the agent.
        env_config: The environment's config.
        agents_config: The agent's observations and reward.
        wandb_extras: The run's agent and mode, for W&B.
    """

    training_run_name: str
    process_configs: dict[str, dict[str, Any]]
    env_config: dict[str, Any]
    agents_config: AgentsConfig
    wandb_extras: dict[str, Any]


def _agent_config(
    agent: Mapping[str, Any], *, max_steps_per_episode: int, output_dir: str
) -> dict[str, Any]:
    """The agent's process config, from its preset.

    Args:
        agent: The run config's ``agent`` section.
        max_steps_per_episode: Steps per episode.
        output_dir: The run's output folder.

    Returns:
        The agent's process config.

    Raises:
        ValueError: On an agent type the experiment does not build.
    """
    agent_type = str(agent["type"])
    if agent_type == "ppo":
        load_model = agent.get("load_model")
        return build_ppo_agent_config(
            max_episodes=int(agent["max_episodes"]),
            max_steps_per_episode=max_steps_per_episode,
            train_epochs_per_episode=int(agent["train_epochs_per_episode"]),
            train_batch_size=int(agent["train_batch_size"]),
            model_save_path=os.path.join(output_dir, "model"),
            model_load_path=None if load_model is None else str(load_model),
            eval_only=bool(agent.get("eval", False)),
        )
    if agent_type == "dreamer":
        load_model = agent.get("load_model")
        return build_dreamer_agent_config(
            max_episodes=int(agent["max_episodes"]),
            max_steps_per_episode=max_steps_per_episode,
            model_save_path=os.path.join(output_dir, "model"),
            logdir=os.path.join(output_dir, "logs"),
            dreamer_configs=[str(name) for name in agent["dreamer_configs"]],
            dreamer_overrides=dict(agent.get("dreamer_overrides") or {}),
            model_load_path=None if load_model is None else str(load_model),
        )
    if agent_type == "oracle":
        return build_pose_oracle_config(
            pose_deg=[float(angle) for angle in agent["pose_deg"]],
            summary_path=os.path.join(output_dir, ORACLE_SUMMARY),
        )
    if agent_type == "beacon":
        return build_beacon_agent_config(
            settle_s=float(agent["settle_s"]),
            window_s=float(agent["window_s"]),
            wall_limit_mm=float(agent["wall_limit_mm"]),
            artifacts_dir=output_dir,
            beacon={
                k: v for k, v in agent.items() if k not in _BEACON_RUN_KEYS
            },
        )
    raise ValueError(
        f"Unknown agent type {agent_type!r}; foil_control builds 'ppo', "
        "'dreamer', 'oracle' and 'beacon'."
    )


def build_run(config: Mapping[str, Any], *, output_dir: str) -> FoilRun:
    """Build everything a run hands the environment, starting nothing.

    Args:
        config: The resolved run config.
        output_dir: The run's output folder.

    Returns:
        The run's processes, environment config, agents config and W&B
        identity.
    """
    agent = config["agent"]
    agent_type = str(agent["type"])
    mode = str(config["mode"])
    max_episodes = int(agent["max_episodes"])
    max_steps_per_episode = int(config["max_steps_per_episode"])
    timestamp = main_process_timestamp(fmt="%Y%m%d_%H%M%S")
    training_run_name = f"{agent_type}_foil_{timestamp}"

    agent_config = _agent_config(
        agent,
        max_steps_per_episode=max_steps_per_episode,
        output_dir=output_dir,
    )
    if agent_type == "beacon":
        # One episode holds the whole campaign: every pose's steps, then
        # the step that ends it.
        steps_per_pose = (
            agent_config["settle_steps"] + agent_config["window_steps"]
        )
        max_steps_per_episode = int(agent["budget"]) * steps_per_pose + 1
    # The propellers alone: the agent commands the foil, not cylinders.
    propellers = build_motor_layout(
        prop_ids=[int(i) for i in config["propellers"]["prop_ids"]],
        prop_speeds_rpm=[
            float(s) for s in config["propellers"]["prop_speeds_rpm"]
        ],
        cylinder_ids=[],
        cylinder_max_rpm=0.0,
    )
    return FoilRun(
        training_run_name=training_run_name,
        process_configs=build_process_configs(
            agent_type=agent_type,
            agent_config=agent_config,
            propellers=propellers,
        ),
        env_config=build_env_config(
            training_run_name=training_run_name,
            max_episodes=max_episodes,
            max_steps_per_episode=max_steps_per_episode,
            reset_settle_s=float(config["reset_settle_s"]),
            experiment_name=EXPERIMENT_NAME,
            propellers=propellers,
        ),
        agents_config=build_agents_config(mode),
        wandb_extras={"agent": agent_type, "mode": mode},
    )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run a single foil_control experiment.

    Args:
        cfg: Hydra config selecting the agent and the reward mode.
    """
    config = cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))
    run = build_run(config, output_dir=HydraConfig.get().runtime.output_dir)
    print(
        f"[{_LOG_TAG}] agent={run.wandb_extras['agent']} "
        f"mode={run.wandb_extras['mode']} run={run.training_run_name}"
    )

    channel = maybe_start_channel(config)
    try:
        run_flowgames_experiment(
            experiment_name=EXPERIMENT_NAME,
            training_run_name=run.training_run_name,
            network_config=NETWORK_CONFIG,
            process_configs=run.process_configs,
            env_config=run.env_config,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
            agents_config=run.agents_config,
            wandb_extras=run.wandb_extras,
            log_tag=_LOG_TAG,
        )
    finally:
        if channel is not None:
            channel.close()


if __name__ == "__main__":
    main()
