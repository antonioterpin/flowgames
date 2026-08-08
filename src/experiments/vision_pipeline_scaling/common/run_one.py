"""Shared fixed-policy execution core for vision-scaling setups."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from experiments.shared.rewards import reward_zero
from experiments.shared.viewer import (
    VIEWER_AGENT_ID,
    add_viewer_agent,
)
from flowgames.agents.types import AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState


@dataclass(frozen=True)
class AgentServerConstants:
    """Agent-server RPC and synchronization settings."""

    env_agent_rpc_port: int
    env_agent_server_name: str
    sync_actions: bool
    sync_obs: bool


def training_run_name(
    run_name_prefix: str,
    run_timestamp: str,
    config: dict[str, Any],
) -> str:
    """Return a run name containing the vision scaling axes."""
    topic_hz = format(float(config["topic_hz"]), "g")
    return (
        f"{run_name_prefix}_shape{int(config['image_shape'])}_hz{topic_hz}_"
        f"{config['vision_mode']}_{run_timestamp}"
    )


def run_experiment(
    *,
    config: dict[str, Any],
    experiment_name: str,
    run_name_prefix: str,
    network_config: TinyNetworkConfig,
    agent_server: AgentServerConstants,
    teams_from_config: Callable[[dict[str, Any]], list[Any]],
    team_agent_id: Callable[[str], str],
    build_base_configs: Callable[
        [dict[str, Any], list[Any]],
        tuple[
            dict[str, dict[str, Any]],
            dict[str, Any],
            dict[str, Callable[..., Any]],
            dict[str, list[str]],
        ],
    ],
    build_viewer_config: Callable[[dict[str, Any], list[Any]], dict[str, Any]],
) -> None:
    """Run one fixed-policy experiment with the normal environment lifecycle.

    Args:
        config: Fully-resolved trial config.
        experiment_name: Experiment name used for logging and artifacts.
        run_name_prefix: Prefix used for run logging and artifacts.
        network_config: TinyROS network configuration for the experiment.
        agent_server: Agent-server RPC and synchronization constants.
        teams_from_config: Extract team configurations from the resolved config.
        team_agent_id: Function to compute the agent ID for a given team name.
        build_base_configs: Build environment, agent, and launcher configs.
        build_viewer_config: Build the experiment viewer configuration.

    Raises:
        ValueError: If required configuration is missing or invalid.
    """
    teams_cfg = config.get("teams")
    if not isinstance(teams_cfg, dict):
        raise ValueError("config is missing a 'teams' mapping")
    teams = teams_from_config(teams_cfg)
    n_episodes = int(config["n_episodes"])
    max_steps_per_episode = int(config["max_steps_per_episode"])
    print(
        f"[vision scaling] n_episodes={n_episodes} "
        f"max_steps_per_episode={max_steps_per_episode} "
        f"teams={sorted(teams_cfg)}"
    )

    process_configs, env_config, launcher_fns, obs_specs = build_base_configs(
        config, teams
    )
    reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]] = {}
    reward_fn_keys: dict[str, str] = {}
    for team in teams:
        agent_id = team_agent_id(team.name)
        reward_key = f"{agent_id}__zero_reward"
        reward_fns[reward_key] = reward_zero
        reward_fn_keys[agent_id] = reward_key

    viewer_obs_spec: list[str] | None = None
    if bool(config.get("viewer", False)):
        viewer_obs_spec = add_viewer_agent(
            build_viewer_config(config, teams),
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
            reward_fn_keys=reward_fn_keys,
        )

    viewer_ids: set[str] = set()
    if viewer_obs_spec is not None:
        obs_specs[VIEWER_AGENT_ID] = viewer_obs_spec
        viewer_ids.add(VIEWER_AGENT_ID)
    agents_config = AgentsConfig.make(
        env_agent_rpc_port=agent_server.env_agent_rpc_port,
        env_agent_server_name=agent_server.env_agent_server_name,
        obs_barrier=agent_server.sync_obs,
        async_obs_agents=(
            viewer_ids if agent_server.sync_obs else set(reward_fn_keys)
        ),
        async_action_agents=(
            viewer_ids if agent_server.sync_actions else set(reward_fn_keys)
        ),
        game=reward_fn_keys,
        obs_specs=obs_specs,
        video_logs=None,
    )

    run_timestamp = os.environ.get(
        "FLOWGAMES_EXPERIMENT_TIMESTAMP",
        datetime.now().strftime("%Y%m%d_%H%M%S"),
    )
    env_config["experiment"] = experiment_name
    env_config["training_run_name"] = training_run_name(
        run_name_prefix, run_timestamp, config
    )
    env_config["max_episodes"] = n_episodes
    env_config["max_steps_per_episode"] = max_steps_per_episode
    env_config["wandb_extras"] = {
        "image_shape": int(config["image_shape"]),
        "topic_hz": float(config["topic_hz"]),
        "vision_mode": str(config["vision_mode"]),
    }

    env: FlowGamesEnvironment | None = None
    try:
        env = FlowGamesEnvironment(
            config=env_config,
            agents_config=agents_config,
            network_config=network_config,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            reward_fns=reward_fns,
        )
        env.setup()
        successful = env.wait_for_shutdown()
        if not successful:
            print("[vision scaling] Environment shutdown timed out or failed.")
    finally:
        try:
            if env is not None:
                env.request_shutdown(wait=True, timeout=10)
        except Exception as exc:
            print(f"[vision scaling] WARNING: shutdown error: {exc}")
        gg.finish(wait_for_host=False)
