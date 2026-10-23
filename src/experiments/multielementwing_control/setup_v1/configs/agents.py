"""Agents config for multielementwing_control (setup_v1)."""

from __future__ import annotations

from experiments.multielementwing_control.setup_v1.configs.network import (
    Topics,
)
from flowgames.agents.types import AgentsConfig

ENV_AGENT_RPC_PORT: int = 2500
ENV_AGENT_SERVER_NAME: str = "flowgames.agent.server"
REWARD_FN: str = "lift_to_drag"


class Agents:
    """Agent names used in multielementwing control."""

    AGENT_0 = "agent0"


def build_agents_config() -> AgentsConfig:
    """Build the config of the single agent.

    The agent observes the 10-value observation topic and is rewarded on
    the lift-to-drag ratio. Observations and actions are asynchronous, as
    in drag control.

    Returns:
        The :class:`AgentsConfig` of the run.
    """
    game = {Agents.AGENT_0: REWARD_FN}
    return AgentsConfig.make(
        env_agent_rpc_port=ENV_AGENT_RPC_PORT,
        env_agent_server_name=ENV_AGENT_SERVER_NAME,
        obs_barrier=False,
        async_obs_agents=set(game),
        async_action_agents=set(game),
        game=game,
        obs_specs={Agents.AGENT_0: [Topics.OBSERVATION]},
        video_logs=None,
    )
