"""Launcher function registry for foil_control (setup_v1)."""

from collections.abc import Callable
from typing import Any

from experiments.foil_control.setup_v1.ldmax_analysis import (
    launch_ldmax_analysis_agent,
)
from experiments.open_loop_optimization.foil_v1.session import (
    launch_beacon_agent,
)
from experiments.replay.shared.agents.replay import launch_replay_agent
from flowgames.actuation import launch_actuator
from flowgames.loadcell.load_cell_launcher import launch_load_cell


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


launcher_fns: dict[str, Callable[..., Any]] = {
    "launch_actuator": launch_actuator,
    "launch_load_cell": launch_load_cell,
    "launch_ppo_agent": _launch_ppo_agent,
    "launch_dreamer_agent": _launch_dreamer_agent,
    "launch_beacon_agent": launch_beacon_agent,
    "launch_ldmax_analysis_agent": launch_ldmax_analysis_agent,
    "launch_replay_agent": launch_replay_agent,
}
