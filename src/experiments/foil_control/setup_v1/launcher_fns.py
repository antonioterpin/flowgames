"""Launcher function registry for foil_control (setup_v1)."""

from collections.abc import Callable
from typing import Any

from tinyros import TinyNetworkConfig

from experiments.foil_control.setup_v1.force_mean import force_mean_filter
from experiments.foil_control.setup_v1.ldmax_analysis import (
    launch_ldmax_analysis_agent,
)
from experiments.shared.agents.oracle import launch_oracle_agent
from experiments.shared.agents.replay import launch_replay_agent
from flowgames.actuation import launch_actuator
from flowgames.agents.types import AgentsConfig
from flowgames.aux_nodes.filter_bank import launch_filter_bank
from flowgames.loadcell.load_cell_launcher import launch_load_cell
from flowgames.recording.launcher import launch_recording


def launch_force_mean(
    config: dict[str, Any],
    agents_config: AgentsConfig,
    network_config: TinyNetworkConfig,
) -> None:
    """Publish episode mean lift, mean drag and sample count.

    Args:
        config: Filter bank publication settings.
        agents_config: Agent configuration passed to the launcher.
        network_config: Force input and estimate output connections.
    """
    launch_filter_bank(
        config,
        agents_config,
        network_config,
        filter_fn_factory=force_mean_filter,
    )


def _launch_camera(*args: Any, **kwargs: Any) -> None:
    """Load the camera stack only when flow observations are enabled."""
    from flowgames.vision import (  # noqa: PLC0415 - optional vision process
        launch_camera,
    )

    launch_camera(*args, **kwargs)


def _launch_ppo_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call the PPO launcher lazily (imports stable_baselines3)."""
    from experiments.shared.agents.ppo import (  # noqa: PLC0415 - optional extra imported at launch
        launch_ppo_agent,
    )

    launch_ppo_agent(*args, **kwargs)


def _launch_dreamer_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call the Dreamer launcher lazily (imports the fork)."""
    from experiments.shared.agents.dreamer import (  # noqa: PLC0415 - the DreamerV3 submodule (JAX) is imported at launch
        launch_dreamer_agent,
    )

    launch_dreamer_agent(*args, **kwargs)


def _launch_beacon_agent(*args: Any, **kwargs: Any) -> None:
    """Import the BEACON solver and reporting tools when selected."""
    from experiments.open_loop_optimization.foil_v1.agent import (  # noqa: PLC0415 - solver and plotting imports belong to the selected agent
        launch_beacon_agent,
    )

    launch_beacon_agent(*args, **kwargs)


# The learners' launchers are wrapped so stable_baselines3 and the DreamerV3
# fork are imported only when their agent is launched, not when a run's
# configs are built.
launcher_fns: dict[str, Callable[..., Any]] = {
    "launch_force_mean": launch_force_mean,
    "launch_actuator": launch_actuator,
    "launch_load_cell": launch_load_cell,
    "launch_camera": _launch_camera,
    "launch_ppo_agent": _launch_ppo_agent,
    "launch_dreamer_agent": _launch_dreamer_agent,
    "launch_beacon_agent": _launch_beacon_agent,
    "launch_ldmax_analysis_agent": launch_ldmax_analysis_agent,
    "launch_recording": launch_recording,
    "launch_replay_agent": launch_replay_agent,
    "launch_oracle_agent": launch_oracle_agent,
}
