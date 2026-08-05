"""Atomic evaluator entry point for open_loop_optimization (setup_v1).

Loads a fully-resolved config from the YAML path given as argv[1],
delegates the shared trial loop to
:func:`experiments.open_loop_optimization.common.run_one.run_trial`,
and prints a single ``__FLOWGAMES_TEAM_SCORES__ {...}`` marker line to
stdout so the parent evaluator can pick up the per-team average reward.
"""

from __future__ import annotations

import json
import os
import sys

from experiments.open_loop_optimization.common.run_one import (
    TEAM_SCORES_MARKER,
    AgentServerConstants,
    run_trial,
)
from experiments.open_loop_optimization.setup_v1.base_configs import (
    build_base_configs,
    build_viewer_config,
    team_agent_id,
    teams_from_config,
)
from experiments.open_loop_optimization.setup_v1.configs.agents import (
    ENV_AGENT_RPC_PORT,
    ENV_AGENT_SERVER_NAME,
    SYNC_ACTIONS,
    SYNC_OBS,
)
from experiments.open_loop_optimization.setup_v1.configs.network import (
    NETWORK_CONFIG,
)

EXPERIMENT_NAME: str = "open_loop_optimization"

_AGENT_SERVER: AgentServerConstants = AgentServerConstants(
    env_agent_rpc_port=ENV_AGENT_RPC_PORT,
    env_agent_server_name=ENV_AGENT_SERVER_NAME,
    sync_actions=SYNC_ACTIONS,
    sync_obs=SYNC_OBS,
)

__all__ = ["EXPERIMENT_NAME", "TEAM_SCORES_MARKER", "run_one"]


def run_one(cfg_path: str) -> dict[str, float]:
    """Run a single trial and return the per-team average reward.

    Args:
        cfg_path: Path to the fully-resolved trial config YAML.

    Returns:
        Mapping of team agent id to that team's average reward.
    """
    return run_trial(
        cfg_path=cfg_path,
        experiment_name=EXPERIMENT_NAME,
        run_name_prefix="olo",
        network_config=NETWORK_CONFIG,
        agent_server=_AGENT_SERVER,
        build_base_configs=build_base_configs,
        teams_from_config=teams_from_config,
        team_agent_id=team_agent_id,
        extra_wandb_config={
            "solver": os.environ.get("FLOWGAMES_SOLVER", "unknown"),
        },
        build_viewer_config=build_viewer_config,
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    team_scores: dict[str, float] = run_one(cfg_path=sys.argv[1])
    print(f"{TEAM_SCORES_MARKER} {json.dumps(team_scores)}")
    sys.stdout.flush()
    sys.stderr.flush()
    # Exit without interpreter cleanup: goggles' atexit backstop waits up
    # to 30 s for the logging host, which deliberately outlives this
    # process to finish dispatching and syncing the trial's W&B runs.
    # Everything the parent reads is flushed above, and the environment's
    # own teardown already ran inside run_one.
    os._exit(0)
