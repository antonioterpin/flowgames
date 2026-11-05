"""Shared replay launcher lifecycle for setup_v0 / setup_v1.

Both replay entry points differ only in how they parse their Hydra
config (v0 has per-node ``props`` / ``motor`` sections, v1 has a single
``spec``) and in setup-specific W&B tags. This module builds the
:class:`AgentsConfig` from the replay ``game`` mapping and then
delegates the rest of the lifecycle to
:func:`experiments.shared.experiment_lifecycle.run_flowgames_experiment`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf
from tinyros import TinyNetworkConfig

from experiments.shared.experiment_lifecycle import run_flowgames_experiment
from flowgames.agents.types import AgentsConfig, ObservationSpec
from flowgames.environment.state import FlowGamesEnvironmentState

__all__ = ["run_replay", "section_as_dict"]

_RewardFn = Callable[[FlowGamesEnvironmentState], float]


def section_as_dict(cfg: DictConfig, name: str) -> dict[str, Any] | None:
    """Return ``cfg[name]`` as a resolved plain dict, or ``None`` if absent.

    Args:
        cfg: Hydra config to read the section from.
        name: Key of the section to extract.

    Returns:
        The resolved section as a plain dict, or ``None`` if ``name`` is
        absent from ``cfg``.
    """
    raw = cfg.get(name)
    if raw is None:
        return None
    return cast("dict[str, Any]", OmegaConf.to_container(raw, resolve=True))


def run_replay(
    *,
    experiment_name: str,
    training_run_name: str,
    network_config: TinyNetworkConfig,
    env_agent_rpc_port: int,
    env_agent_server_name: str,
    sync_actions: bool,
    sync_obs: bool,
    process_configs: dict[str, dict[str, Any]],
    env_config: dict[str, Any],
    launcher_fns: dict[str, Callable[..., Any]],
    reward_fns: dict[str, _RewardFn],
    game: dict[str, str],
    wandb_extras: Mapping[str, Any],
    log_tag: str,
) -> None:
    """Drive one full replay session end-to-end.

    Args:
        experiment_name: W&B ``experiment`` tag.
        training_run_name: W&B run name.
        network_config: Setup-specific tiny network config.
        env_agent_rpc_port: Agent/env bridge port.
        env_agent_server_name: Agent/env bridge server name.
        sync_actions: Whether the env waits for all actions each step.
        sync_obs: Whether the env waits for all observations each step.
        process_configs: Per-process configs from the setup's
            ``build_configs``.
        env_config: Environment-level config from ``build_configs``.
        launcher_fns: Launcher function registry from ``build_configs``.
        reward_fns: Reward function mapping from ``build_configs``.
        game: Mapping ``agent_id -> reward_key`` from ``build_configs``.
        wandb_extras: Extra per-setup fields to merge into the W&B run
            config (e.g. motor counts, agent ids).
        log_tag: Short prefix used in stdout messages (e.g. ``replay_v1``).
    """
    obs_specs: dict[str, ObservationSpec] = {agent_id: [] for agent_id in game}
    agent_ids: set[str] = set(game)
    agents_config: AgentsConfig = AgentsConfig.make(
        env_agent_rpc_port=env_agent_rpc_port,
        env_agent_server_name=env_agent_server_name,
        obs_barrier=sync_obs,
        async_obs_agents=None if sync_obs else agent_ids,
        async_action_agents=None if sync_actions else agent_ids,
        game=game,
        obs_specs=obs_specs,
        video_logs=None,
    )

    run_flowgames_experiment(
        experiment_name=experiment_name,
        training_run_name=training_run_name,
        network_config=network_config,
        process_configs=process_configs,
        env_config=env_config,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
        agents_config=agents_config,
        wandb_extras=wandb_extras,
        log_tag=log_tag,
    )
