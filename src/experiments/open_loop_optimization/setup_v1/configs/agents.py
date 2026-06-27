"""Agent-side constants for open_loop_optimization (setup_v1).

The :class:`AgentsConfig` itself is assembled in ``run_one`` so it can
install per-team wrapped reward functions for accumulation.
"""

ENV_AGENT_RPC_PORT = 2500
ENV_AGENT_SERVER_NAME = "flowgames.agent.server"
SYNC_ACTIONS = False
SYNC_OBS = False
