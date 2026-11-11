"""Generic environment creation factory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.phase_clock import (
    PHASE_CLOCK_OBS_SHAPE,
)
from flowgames.types import PHASE_CLOCK_OBS_KEY

if TYPE_CHECKING:
    from flowgames.environment.wrappers.gym_env import FlowGamesGymEnv
    from flowgames.environment.wrappers.gymnasium_env import (
        FlowGamesGymnasiumEnv,
    )

    EnvType = FlowGamesGymEnv | FlowGamesGymnasiumEnv


def make_env_impl(
    env_class: type[EnvType],
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> EnvType:
    """Generic environment factory function.

    Creates an environment instance by resolving the RPC endpoint from network
    config
    and instantiating the provided environment class.

    Args:
        env_class: The environment class to instantiate.
        config: Configuration dictionary for the environment.
        agents_config: Configuration for agents.
        network_config: Network configuration.

    Returns:
        An instance of the provided environment class.
    """
    # Resolve RPC endpoint (env-agent server)
    env_node_name: str = config["env_node_name"]
    env_node = network_config.get_node_by_name(env_node_name)
    rpc_host = env_node.host
    rpc_port = agents_config.env_agent_rpc_port
    agent_id = config["agent_id"]
    obs_shapes = dict(config["obs_shapes"])
    if agents_config.agents[agent_id].phase_clock_hz is not None:
        if PHASE_CLOCK_OBS_KEY in obs_shapes:
            raise ValueError(
                f"Reserved observation key {PHASE_CLOCK_OBS_KEY!r} is "
                "already present in obs_shapes."
            )
        obs_shapes[PHASE_CLOCK_OBS_KEY] = PHASE_CLOCK_OBS_SHAPE

    return env_class(
        agent_id=agent_id,
        rpc_host=rpc_host,
        rpc_port=rpc_port,
        action_descriptions=config["action_descriptions"],
        obs_shapes=obs_shapes,
        obs_polling_freq=config["obs_polling_freq"],
        observation_transform=config.get("observation_transform"),
        repeat_terminal_reward=config.get("repeat_terminal_reward", True),
    )
