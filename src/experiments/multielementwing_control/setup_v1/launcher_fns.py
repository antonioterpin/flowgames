"""Launcher function registry for multielementwing_control (setup_v1)."""

from collections.abc import Callable
from functools import partial
from typing import Any

from tinyros import TinyNetworkConfig

from experiments.multielementwing_control.setup_v1.filters import (
    observation_filter_factory,
)
from experiments.shared.agents.replay import launch_replay_agent
from flowgames.actuation import launch_actuator
from flowgames.agents.types import AgentsConfig
from flowgames.aux_nodes.filter_bank import (
    launch_filter_bank as _launch_filter_bank_base,
)


def launch_filter_bank(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Filter bank launcher with the observation filter bound.

    The filter selects the active elements named by the config's
    ``active_elements``.

    Args:
        config: Filter-bank node configuration dict.
        agents_config: Agent wiring config passed through to the node.
        network_config: TinyROS network configuration for the node.
    """
    _launch_filter_bank_base(
        config,
        agents_config,
        network_config,
        filter_fn_factory=partial(
            observation_filter_factory, config["active_elements"]
        ),
    )


def _launch_dreamer_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call the Dreamer launcher (imports JAX and Dreamer)."""
    from experiments.shared.agents.dreamer import (  # noqa: PLC0415 - the DreamerV3 submodule (JAX) is imported at launch
        launch_dreamer_agent,
    )

    launch_dreamer_agent(*args, **kwargs)


def _launch_beacon_agent(*args: Any, **kwargs: Any) -> None:
    """Load the numerical search implementation only for the search agent."""
    from experiments.multielementwing_control.setup_v1.search import (  # noqa: PLC0415 - solver imports belong to the selected agent
        launch_beacon_agent,
    )

    launch_beacon_agent(*args, **kwargs)


def _launch_camera(*args: Any, **kwargs: Any) -> None:
    """Load the camera only when live flow is selected."""
    from flowgames.vision import (  # noqa: PLC0415 - camera imports belong to its process
        launch_camera,
    )

    launch_camera(*args, **kwargs)


def _launch_ppo_agent(*args: Any, **kwargs: Any) -> None:
    """Load PPO only in the selected learning process."""
    from experiments.shared.agents.ppo import (  # noqa: PLC0415 - learner imports belong to its process
        launch_ppo_agent,
    )

    launch_ppo_agent(*args, **kwargs)


# Dreamer is imported only in the agent process, so building the configs
# needs neither JAX nor the DreamerV3 submodule.
launcher_fns: dict[str, Callable[..., Any]] = {
    "launch_actuator": launch_actuator,
    "launch_camera": _launch_camera,
    "launch_ppo_agent": _launch_ppo_agent,
    "launch_filter_bank": launch_filter_bank,
    "launch_dreamer_agent": _launch_dreamer_agent,
    "launch_beacon_agent": _launch_beacon_agent,
    "launch_replay_agent": launch_replay_agent,
}
