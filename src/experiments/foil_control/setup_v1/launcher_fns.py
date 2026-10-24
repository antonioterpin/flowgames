"""Launcher function registry for foil_control (setup_v1)."""

from collections.abc import Callable
from typing import Any

from experiments.foil_control.setup_v1.pose_oracle import launch_pose_oracle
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


def _launch_beacon_agent(*args: Any, **kwargs: Any) -> None:
    """Resolve and call BEACON's launcher lazily (imports gpytorch)."""
    from experiments.open_loop_optimization.foil_v1.session import (  # noqa: PLC0415 - the beacon extra is imported at launch
        launch_beacon_agent,
    )

    launch_beacon_agent(*args, **kwargs)


# The agents' launchers are wrapped so stable_baselines3, the DreamerV3 fork
# and gpytorch are imported only when their agent is launched, not when a
# run's configs are built.
launcher_fns: dict[str, Callable[..., None]] = {
    "launch_actuator": launch_actuator,
    "launch_load_cell": launch_load_cell,
    "launch_ppo_agent": _launch_ppo_agent,
    "launch_dreamer_agent": _launch_dreamer_agent,
    "launch_beacon_agent": _launch_beacon_agent,
    "launch_pose_oracle": launch_pose_oracle,
}
