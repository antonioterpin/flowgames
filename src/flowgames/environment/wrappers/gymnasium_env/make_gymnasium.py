"""Make Gymnasium environment."""

from typing import Any

from tinyros import TinyNetworkConfig

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers._make_env_impl import make_env_impl
from flowgames.environment.wrappers.gymnasium_env.gymnasium_wrapper import (
    FlowGamesGymnasiumEnv,
)


def make_env(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> FlowGamesGymnasiumEnv:
    """Make Gymnasium environment.

    Args:
        config: Configuration dictionary for the environment.
        agents_config: Configuration for agents.
        network_config: Network configuration.

    Returns:
        An instance of the Gymnasium environment.
    """
    return make_env_impl(  # type: ignore
        FlowGamesGymnasiumEnv, config, agents_config, network_config
    )
