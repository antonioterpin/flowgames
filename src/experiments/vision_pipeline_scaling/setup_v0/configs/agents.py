"""Agent RPC constants for vision scaling setup-v0."""

from __future__ import annotations

import os

ENV_AGENT_RPC_PORT_ENV = "FLOWGAMES_ENV_AGENT_RPC_PORT"
ENV_AGENT_RPC_PORT = int(os.getenv(ENV_AGENT_RPC_PORT_ENV, "2500"))
ENV_AGENT_SERVER_NAME = "flowgames.agent.server"
SYNC_ACTIONS = False
SYNC_OBS = False


def team_agent_id(team_name: str) -> str:
    """Return a stable identifier for a configured team."""
    return f"team_{team_name}"
