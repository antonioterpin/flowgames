"""Agents config for open_loop_optimization (setup_v0)."""

from __future__ import annotations

import os

# Env var the solver evaluator sets to a fresh free port per trial so
# back-to-back trials never collide on the agent RPC server (a fixed port
# lingers in TIME_WAIT after a trial exits -> "Address already in use").
ENV_AGENT_RPC_PORT_ENV = "FLOWGAMES_ENV_AGENT_RPC_PORT"
ENV_AGENT_RPC_PORT = int(os.getenv(ENV_AGENT_RPC_PORT_ENV, "2500"))
ENV_AGENT_SERVER_NAME = "flowgames.agent.server"
SYNC_ACTIONS = False
SYNC_OBS = False


def team_agent_id(team_name: str) -> str:
    """Stable agent identifier for a team.

    Args:
        team_name: Team name (e.g. ``"motor"`` or ``"prop"``).

    Returns:
        The agent identifier string ``f"team_{team_name}"``.
    """
    return f"team_{team_name}"
