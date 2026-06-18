"""Shared FlowGames experiment lifecycle helper.

Every Hydra-driven experiment (drag_control, replay, future) runs the
same outer loop: attach a goggles W&B handler, construct a
:class:`FlowGamesEnvironment` from pre-built configs, call
``setup`` / ``wait_for_shutdown`` / ``request_shutdown``, and call
``gg.finish``. Setup-specific code only needs to build the configs.

``run_flowgames_experiment`` is deliberately *side-effectful*: it
mutates goggles global state and blocks on the environment. Callers
should have already composed ``process_configs``, ``env_config``,
``launcher_fns``, ``reward_fns`` and an ``AgentsConfig`` before
invoking it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState

__all__ = ["run_flowgames_experiment"]

_RewardFn = Callable[[FlowGamesEnvironmentState], float]


def run_flowgames_experiment(
    *,
    experiment_name: str,
    training_run_name: str,
    network_config: TinyNetworkConfig,
    process_configs: dict[str, dict[str, Any]],
    env_config: dict[str, Any],
    launcher_fns: dict[str, Callable[..., Any]],
    reward_fns: dict[str, _RewardFn],
    agents_config: AgentsConfig,
    wandb_extras: Mapping[str, Any] | None = None,
    log_tag: str,
    wandb_project: str = "flowgames",
) -> None:
    """Drive one FlowGames experiment run end-to-end.

    Args:
        experiment_name: W&B ``experiment`` tag.
        training_run_name: W&B run name; also logged under
            ``training_run``.
        network_config: Setup-specific tiny network config.
        process_configs: Per-process configs from the setup's builder.
        env_config: Environment-level config from the setup's builder.
        launcher_fns: Launcher function registry.
        reward_fns: Reward function mapping.
        agents_config: Fully-built :class:`AgentsConfig` (reward modes
            already bound if relevant).
        wandb_extras: Optional per-run fields merged into the W&B run
            config (agent type, mode, motor layout, etc.).
        log_tag: Short prefix used in stdout lifecycle messages
            (e.g. ``"drag_control"``, ``"replay_v1"``).
        wandb_project: W&B project name (default ``"flowgames"``).
    """
    wandb_config: dict[str, Any] = {
        "experiment": experiment_name,
        "training_run": training_run_name,
    }
    if wandb_extras:
        wandb_config.update(dict(wandb_extras))

    gg.attach(
        handler=gg.WandBHandler(project=wandb_project, config=wandb_config),
        scopes=["flowgames"],
    )

    env: FlowGamesEnvironment = FlowGamesEnvironment(
        config=env_config,
        agents_config=agents_config,
        network_config=network_config,
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
    )

    try:
        print(f"[{log_tag}] Setting up environment...")
        env.setup()
        print(f"[{log_tag}] Environment setup complete.")
        successful: bool = env.wait_for_shutdown()
        if successful:
            print(f"[{log_tag}] Env shutdown completed successfully.")
        else:
            print(f"[{log_tag}] Env shutdown did not complete successfully.")
    finally:
        print(f"[{log_tag}] Shutting down...")
        env.request_shutdown(wait=True)
        gg.finish()
        print(f"[{log_tag}] Shutdown complete.")
