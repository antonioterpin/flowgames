"""Environment config and propeller layout for multielementwing_control.

Before every episode the reset moves the multielementwing to its home
pose and waits until it is there, stops the propellers, starts them again
at their preset speed, and waits for the flow to settle. The load cells
keep the tare the node made at start.

The propellers are MyActuator motors that hold the flow at a constant
signed speed. The agent never commands them; the reset sets them from
their reset values. A normalized command is multiplied by the motor's
``max_actuation_speed``, so a propeller at signed speed ``s`` RPM gets
``max_actuation_speed = |s|`` and the reset value ``sign(s)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from flowgames.actuation.multielementwing.coordinates import (
    coords_to_command,
)
from flowgames.environment.types import FlowGamesCmd
from flowgames.validation import is_number

# Top speed of a propeller whose preset speed is 0, which the motor
# config needs to be positive.
_EPS_RPM: float = 1.0


@dataclass(frozen=True)
class PropellerLayout:
    """The propellers of a run.

    Attributes:
        motor_ids: CAN ids of the propellers.
        max_actuation_speed: Top speed of each propeller in RPM, the
            magnitude of its preset speed.
        reset_values: Normalized command of each propeller during an
            episode, in [-1, 1]; times the top speed it is the preset
            speed.
    """

    motor_ids: list[int]
    max_actuation_speed: list[float]
    reset_values: list[float]


def build_propeller_layout(
    *, prop_ids: list[int], prop_speeds_rpm: list[float]
) -> PropellerLayout:
    """Resolve the propeller preset into motor ids, top speeds and resets.

    Args:
        prop_ids: CAN ids of the propellers.
        prop_speeds_rpm: Signed speed of each propeller in RPM.

    Returns:
        The layout, in the preset's order.

    Raises:
        ValueError: If the two lists differ in length.
    """
    if len(prop_ids) != len(prop_speeds_rpm):
        raise ValueError(
            f"prop_ids ({len(prop_ids)}) and prop_speeds_rpm "
            f"({len(prop_speeds_rpm)}) must have the same length."
        )
    if any(not is_number(speed) for speed in prop_speeds_rpm):
        raise ValueError("prop_speeds_rpm must contain finite numbers")
    if any(
        isinstance(mid, bool) or not isinstance(mid, int) for mid in prop_ids
    ):
        raise ValueError("prop_ids must contain integer motor IDs")
    speeds = [float(speed) for speed in prop_speeds_rpm]
    return PropellerLayout(
        motor_ids=[int(motor_id) for motor_id in prop_ids],
        max_actuation_speed=[abs(s) if s else _EPS_RPM for s in speeds],
        reset_values=[float((s > 0) - (s < 0)) for s in speeds],
    )


def home_command(
    home_pose: Sequence[float],
    coord_min: Sequence[float],
    coord_max: Sequence[float],
) -> list[float]:
    """The multielementwing command that moves the setup to its home pose.

    The driver maps a command onto the band of each coordinate, so the
    home pose is sent as the command that this mapping takes back onto it.

    Args:
        home_pose: Home pose in firmware coordinates, inside the bands.
        coord_min: Lower band end of each coordinate.
        coord_max: Upper band end of each coordinate.

    Returns:
        One command value in [-1, 1] per coordinate; 0 for a coordinate
        whose band has zero width.
    """
    command = coords_to_command(list(home_pose), coord_min, coord_max)
    return [min(1.0, max(-1.0, command[i])) for i in range(len(home_pose))]


def _set_actuators(
    node: str, mode: str, values: list[float], *, wait: bool
) -> list[tuple[str, FlowGamesCmd]]:
    """One reset stage that sets the actuators of ``node``."""
    return [
        (
            node,
            FlowGamesCmd(
                command="set_actuators",
                data={"actuation_mode": mode, "values": values, "wait": wait},
            ),
        )
    ]


def build_env_config(
    *,
    training_run_name: str,
    layout: PropellerLayout,
    home_values: list[float],
    max_episodes: int,
    max_steps_per_episode: int,
    reset_settle_s: float,
    experiment_name: str,
    reset_agent: str | None = None,
    reset_pose: Sequence[float] | None = None,
    observe_flow: bool = False,
) -> dict[str, Any]:
    """Build the env config (reset spec and run metadata).

    Args:
        training_run_name: Name identifying this training run.
        layout: The propeller layout.
        home_values: The multielementwing command of the home pose (see
            :func:`home_command`).
        max_episodes: Number of episodes for the run.
        max_steps_per_episode: Maximum number of steps per episode.
        reset_settle_s: Seconds the reset waits for the flow to settle.
        experiment_name: Name of the experiment.
        reset_agent: Agent supplying a candidate pose at each reset.
        reset_pose: Fixed replay pose applied before every episode.
        observe_flow: Include the camera in the episode lifecycle.

    Returns:
        The env config dict for :class:`FlowGamesEnvironment`.
    """
    if not is_number(reset_settle_s) or reset_settle_s < 0:
        raise ValueError("reset_settle_s must be finite and nonnegative")
    if reset_agent is not None and reset_pose is not None:
        raise ValueError("Choose reset_agent or reset_pose")
    config: dict[str, Any] = {
        "env_node_name": Nodes.ENV,
        "command_topics": {
            Nodes.MULTIELEMENTWING: Topics.MULTIELEMENTWING_CMD,
            Nodes.MOTORS: Topics.MOTORS_CMD,
            Nodes.FILTER: Topics.FILTER_CMD,
            **({Nodes.VISION: Topics.VISION_CMD} if observe_flow else {}),
        },
        "reset_spec": [
            _set_actuators(
                Nodes.MULTIELEMENTWING,
                "position",
                list(home_values),
                wait=True,
            ),
            _set_actuators(
                Nodes.MOTORS,
                "speed",
                [0.0] * len(layout.motor_ids),
                wait=False,
            ),
            _set_actuators(
                Nodes.MOTORS, "speed", list(layout.reset_values), wait=False
            ),
            [
                (
                    Nodes.ENV,
                    FlowGamesCmd(
                        command="sleep", data={"duration": reset_settle_s}
                    ),
                )
            ],
        ],
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "experiment": experiment_name,
        "training_run_name": training_run_name,
        "max_episodes": max_episodes,
        "max_steps_per_episode": max_steps_per_episode,
    }

    if reset_pose is not None or reset_agent is not None:
        stage = (
            {"from_agent": reset_agent}
            if reset_agent is not None
            else _set_actuators(
                Nodes.MULTIELEMENTWING,
                "position",
                list(reset_pose or []),
                wait=True,
            )
        )
        config["reset_spec"].extend([stage, config["reset_spec"][-1]])
    return config
