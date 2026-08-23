"""Agents config for drag_control (setup_v0)."""

from __future__ import annotations

from experiments.drag_control.common.agents_config import (
    ENV_AGENT_RPC_PORT,
    ENV_AGENT_SERVER_NAME,
    GAME,
    SYNC_ACTIONS,
    SYNC_OBS,
    VIDEO_LOGS,
    Agents,
    make_setup_agents_config_builder,
    make_setup_obs_specs_builder,
)
from experiments.drag_control.setup_v0.configs.network import Topics

__all__ = [
    "ENV_AGENT_RPC_PORT",
    "ENV_AGENT_SERVER_NAME",
    "GAME",
    "SYNC_ACTIONS",
    "SYNC_OBS",
    "VIDEO_LOGS",
    "Agents",
    "build_agents_config",
    "build_obs_specs",
]

build_obs_specs = make_setup_obs_specs_builder(Topics)
build_agents_config = make_setup_agents_config_builder(Topics)
