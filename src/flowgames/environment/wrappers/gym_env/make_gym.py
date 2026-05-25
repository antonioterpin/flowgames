"""Make Gym environment."""

from typing import Any

from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers._make_env_impl import make_env_impl
from flowgames.environment.wrappers.gym_env.gym_wrapper import FlowGamesGymEnv


def make_env(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> FlowGamesGymEnv:
    """Make Gym environment.

    Args:
        config: Configuration dictionary for the environment.
        agents_config: Configuration for agents.
        network_config: Network configuration.

    Returns:
        An instance of the Gym environment.
    """
    return make_env_impl(FlowGamesGymEnv, config, agents_config, network_config)  # type: ignore
