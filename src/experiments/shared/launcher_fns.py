"""Launcher registry for experiments on the cylinder setup.

The device nodes (actuators, camera, torque sensor), the identity filter
bank that relays the previous action, the RL agents, and the scripted-sine
oracle baseline.
"""

import functools
from collections.abc import Callable
from typing import Any

from tinyros import TinyNetworkConfig

from experiments.shared.agents.oracle import launch_oracle_agent
from experiments.shared.agents.pontryagin import launch_pontryagin_agent
from experiments.shared.filters import identity_filter_factory
from flowgames.actuation import launch_actuator
from flowgames.agents.types import AgentsConfig
from flowgames.aux_nodes.filter_bank import (
    launch_filter_bank as _launch_filter_bank_base,
)
from flowgames.torque.torque_sensor_launcher import launch_torque_sensor
from flowgames.vision.camera_launcher import launch_camera


def launch_filter_bank(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Filter bank launcher with the identity filter pre-bound.

    The config's ``previous_action_dim`` (see
    :func:`experiments.shared.node_configs.load_filter_bank_config`) sets
    the width of the zero the relay bootstraps each episode with.

    Args:
        config: Filter-bank node configuration dict.
        agents_config: Agent wiring config passed through to the node.
        network_config: TinyROS network configuration for the node.
    """
    node_config = dict(config)
    width = node_config.pop("previous_action_dim", None)
    _launch_filter_bank_base(
        node_config,
        agents_config,
        network_config,
        filter_fn_factory=functools.partial(identity_filter_factory, width),
    )


def _launch_ppo_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call the PPO launcher lazily (imports stable_baselines3)."""
    from experiments.shared.agents.ppo import (  # noqa: PLC0415 - optional extra imported at launch
        launch_ppo_agent,
    )

    launch_ppo_agent(*args, **kwargs)


def _launch_sac_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call the SAC launcher lazily."""
    from experiments.shared.agents.sac import (  # noqa: PLC0415 - optional SB3 import stays lazy
        launch_sac_agent,
    )

    launch_sac_agent(*args, **kwargs)


def _launch_dreamer_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call the Dreamer launcher lazily (imports gym/dreamer)."""
    from experiments.shared.agents.dreamer import (  # noqa: PLC0415 - the DreamerV3 submodule (JAX) is imported at launch
        launch_dreamer_agent,
    )

    launch_dreamer_agent(*args, **kwargs)


# Agent launchers are wrapped so their optional dependencies (stable_baselines3
# for SB3 agents, gym for Dreamer) are imported only when that agent is actually
# launched -- not at module import, so running one agent never requires the
# other's dependencies.
launcher_fns: dict[str, Callable[..., None]] = {
    "launch_actuator": launch_actuator,
    "launch_camera": launch_camera,
    "launch_torque_sensor": launch_torque_sensor,
    "launch_filter_bank": launch_filter_bank,
    "launch_ppo_agent": _launch_ppo_agent,
    "launch_sac_agent": _launch_sac_agent,
    "launch_dreamer_agent": _launch_dreamer_agent,
    "launch_pontryagin_agent": launch_pontryagin_agent,
    "launch_oracle_agent": launch_oracle_agent,
}
