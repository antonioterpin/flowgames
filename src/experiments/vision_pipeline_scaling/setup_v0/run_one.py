"""Fixed-policy execution entry point for vision scaling setup-v0."""

from __future__ import annotations

from typing import Any

from experiments.vision_pipeline_scaling.common.run_one import (
    AgentServerConstants,
    run_experiment,
)
from experiments.vision_pipeline_scaling.setup_v0.build_config import (
    build_base_configs,
    build_viewer_config,
    teams_from_config,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.agents import (
    ENV_AGENT_RPC_PORT,
    ENV_AGENT_SERVER_NAME,
    SYNC_ACTIONS,
    SYNC_OBS,
    team_agent_id,
)
from experiments.vision_pipeline_scaling.setup_v0.configs.network import (
    NETWORK_CONFIG,
)

EXPERIMENT_NAME = "vision_pipeline_scaling_v0"

_AGENT_SERVER = AgentServerConstants(
    env_agent_rpc_port=ENV_AGENT_RPC_PORT,
    env_agent_server_name=ENV_AGENT_SERVER_NAME,
    sync_actions=SYNC_ACTIONS,
    sync_obs=SYNC_OBS,
)


def run_one(config: dict[str, Any]) -> None:
    """Run one fixed sine-policy vision-scaling experiment."""
    run_experiment(
        config=config,
        experiment_name=EXPERIMENT_NAME,
        run_name_prefix="vision_scaling_v0",
        network_config=NETWORK_CONFIG,
        agent_server=_AGENT_SERVER,
        teams_from_config=teams_from_config,
        team_agent_id=team_agent_id,
        build_base_configs=build_base_configs,
        build_viewer_config=build_viewer_config,
    )
