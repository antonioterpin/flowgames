"""Atomic evaluator entry point for open_loop_optimization (setup_v0).

Loads a fully-resolved config from the YAML path given as argv[1],
delegates the shared trial loop to
:func:`experiments.open_loop_optimization.shared.run_one.run_trial`,
and prints a single ``__FLOWGAMES_TEAM_SCORES__ {...}`` marker line to
stdout so the parent evaluator can pick up the per-team average reward.
"""

from __future__ import annotations

import json
import sys

from experiments.open_loop_optimization.setup_v0.build_config import (
    build_base_configs,
    build_viewer_config,
    teams_from_config,
)
from experiments.open_loop_optimization.setup_v0.configs.agents import (
    ENV_AGENT_RPC_PORT,
    ENV_AGENT_SERVER_NAME,
    SYNC_ACTIONS,
    SYNC_OBS,
    team_agent_id,
)
from experiments.open_loop_optimization.setup_v0.configs.network import (
    NETWORK_CONFIG,
    Topics,
)
from experiments.open_loop_optimization.shared.run_one import (
    TEAM_SCORES_MARKER,
    AgentServerConstants,
    run_trial,
)
from experiments.shared.sim_channel import maybe_start_channel

EXPERIMENT_NAME = "open_loop_optimization_v0"

_AGENT_SERVER = AgentServerConstants(
    env_agent_rpc_port=ENV_AGENT_RPC_PORT,
    env_agent_server_name=ENV_AGENT_SERVER_NAME,
    sync_actions=SYNC_ACTIONS,
    sync_obs=SYNC_OBS,
)

__all__ = ["EXPERIMENT_NAME", "TEAM_SCORES_MARKER", "run_one"]


def run_one(cfg_path: str) -> dict[str, float]:
    """Run a single trial and return the per-team average reward.

    Args:
        cfg_path: Path to the fully-resolved trial config YAML to load
            and run.

    Returns:
        Mapping of team name -> average reward over the trial episodes.
    """
    return run_trial(
        cfg_path=cfg_path,
        experiment_name=EXPERIMENT_NAME,
        run_name_prefix="olo_v0",
        network_config=NETWORK_CONFIG,
        agent_server=_AGENT_SERVER,
        build_base_configs=build_base_configs,
        teams_from_config=teams_from_config,
        team_agent_id=team_agent_id,
        build_viewer_config=build_viewer_config,
        reward_topics={
            "zero_reward": [],
            "drag_reduction": [Topics.TORQUE_FILTERED],
            "drag_increase": [Topics.TORQUE_FILTERED],
            "resonance": [Topics.MOTOR_SPEED],
        },
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_one.py <cfg.yaml>")
    channel = maybe_start_channel(sys.argv[1])
    try:
        team_scores = run_one(sys.argv[1])
    finally:
        if channel is not None:
            channel.close()
    print(f"{TEAM_SCORES_MARKER} {json.dumps(team_scores)}")
