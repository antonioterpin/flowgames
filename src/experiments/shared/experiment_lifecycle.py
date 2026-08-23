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
import signal
from collections.abc import Callable, Mapping
from typing import Any

import goggles as gg
from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.assemble import force_kill_spawned
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.pids import track_current_process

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


def _raise_keyboard_interrupt(_signum: int, _frame: object) -> None:
    """SIGTERM handler: re-raise as KeyboardInterrupt to unwind the run.

    ``portal`` kills a parent's children only through Python cleanup
    (per-process ``atexit`` hooks); the default SIGTERM death skips all
    of it and orphans the whole component tree with the hardware live.
    """
    raise KeyboardInterrupt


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

    # Register for post-crash recovery: the record outlives this process
    # only on an abrupt exit, where `python -m flowgames.pids` finds it.
    track_current_process(f"experiment:{log_tag}")

    env: FlowGamesEnvironment = FlowGamesEnvironment(
        config=env_config,
        agents_config=agents_config,
        network_config=network_config,
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
    )

    # SIGTERM behaves like Ctrl-C so a `kill` unwinds through the same
    # ordered teardown instead of orphaning the component processes.
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    try:
        print(f"[{log_tag}] Setting up environment...")
        env.setup()
        print(f"[{log_tag}] Environment setup complete.")
        successful: bool = env.wait_for_shutdown()
        if successful:
            print(f"[{log_tag}] Env shutdown completed successfully.")
        else:
            print(f"[{log_tag}] Env shutdown did not complete successfully.")
    except KeyboardInterrupt:
        print(f"[{log_tag}] Interrupted; tearing down.")
    finally:
        # Ignore further signals so an impatient second Ctrl-C cannot cut
        # the teardown short and orphan the tree it is reaping.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            print(f"[{log_tag}] Shutting down...")
            env.request_shutdown(wait=True)
        finally:
            try:
                # The cooperative stop can miss a node still starting up;
                # the sweep guarantees nothing the env spawned survives.
                force_kill_spawned(env, tag=log_tag)
            finally:
                # Nothing is left to orphan past this point, so Ctrl-C may
                # abandon the log sync again.
                signal.signal(signal.SIGINT, previous_sigint)
                signal.signal(signal.SIGTERM, previous_sigterm)
                print(
                    f"[{log_tag}] Finalizing logs (includes the W&B sync "
                    "-- this can take a minute; Ctrl-C abandons it)..."
                )
                try:
                    gg.finish()
                except KeyboardInterrupt:
                    print(
                        f"[{log_tag}] Log sync abandoned; a goggles host "
                        "may keep syncing in the background (kill "
                        "goggles._core.host to stop it)."
                    )
                print(f"[{log_tag}] Shutdown complete.")
