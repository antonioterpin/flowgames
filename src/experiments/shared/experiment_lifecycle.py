"""Shared FlowGames experiment lifecycle helper.

Every Hydra-driven experiment (drag_control, replay, future) runs the
same outer loop: construct a :class:`FlowGamesEnvironment` from
pre-built configs, call ``setup`` / ``wait_for_shutdown`` /
``request_shutdown``, and call ``gg.finish``. Setup-specific code only
needs to build the configs.

The W&B handler belongs to the environment, which attaches exactly one
to the ``flowgames`` scope. This helper only contributes the run's
identifying fields to it, through ``env_config``.

``run_flowgames_experiment`` is deliberately *side-effectful*: it
mutates goggles global state and blocks on the environment. Callers
should have already composed ``process_configs``, ``env_config``,
``launcher_fns``, ``reward_fns`` and an ``AgentsConfig`` before
invoking it.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState

__all__ = ["run_flowgames_experiment", "wandb_enabled_from_env"]


def wandb_enabled_from_env() -> bool:
    """Whether this run attaches the environment's W&B handler.

    An unset ``FLOWGAMES_USE_WANDB`` keeps the environment's default
    (attach), so protocol runs need no flag; an explicit false value
    disables W&B for the run -- a killed diagnostic run then leaves no
    orphaned "crashed" W&B run behind.

    Returns:
        False only when ``FLOWGAMES_USE_WANDB`` is explicitly falsy.
    """
    return os.environ.get(
        "FLOWGAMES_USE_WANDB", "true"
    ).strip().lower() not in (
        "false",
        "0",
        "no",
    )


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
) -> None:
    """Drive one FlowGames experiment run end-to-end.

    The run's W&B identity is written into ``env_config`` rather than
    attached here: the environment owns the single handler on the
    ``flowgames`` scope, and it is the one that reads the project from
    ``flowgames.settings.WANDB_PROJECT``.

    Args:
        experiment_name: W&B ``experiment`` tag.
        training_run_name: W&B run name; also logged under
            ``training_run``.
        network_config: Setup-specific tiny network config.
        process_configs: Per-process configs from the setup's builder.
        env_config: Environment-level config from the setup's builder.
            Mutated with the run's W&B identity and extras.
        launcher_fns: Launcher function registry.
        reward_fns: Reward function mapping.
        agents_config: Fully-built :class:`AgentsConfig` (reward modes
            already bound if relevant).
        wandb_extras: Optional per-run fields merged into the W&B run
            config (agent type, mode, motor layout, etc.).
        log_tag: Short prefix used in stdout lifecycle messages
            (e.g. ``"drag_control"``, ``"replay_v1"``).
    """
    env_config["experiment"] = experiment_name
    env_config["training_run_name"] = training_run_name
    env_config["wandb_extras"] = dict(wandb_extras or {})
    env_config.setdefault("use_wandb", wandb_enabled_from_env())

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
        try:
            env.request_shutdown(wait=True)
        except KeyboardInterrupt:
            print(
                f"[{log_tag}] Interrupted during teardown; components may "
                "be left running (free ports with fuser -k if needed)."
            )
        print(
            f"[{log_tag}] Finalizing logs (includes the W&B sync -- this "
            "can take a minute; Ctrl-C abandons it)..."
        )
        try:
            gg.finish()
        except KeyboardInterrupt:
            print(
                f"[{log_tag}] Log sync abandoned; a goggles host may keep "
                "syncing in the background (kill goggles._core.host to "
                "stop it)."
            )
        print(f"[{log_tag}] Shutdown complete.")
