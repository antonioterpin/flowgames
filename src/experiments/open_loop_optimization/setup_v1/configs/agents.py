"""Agent-side constants for open_loop_optimization (setup_v1).

The :class:`AgentsConfig` itself is assembled in ``run_one`` so it can
install per-team wrapped reward functions for accumulation.
"""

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
