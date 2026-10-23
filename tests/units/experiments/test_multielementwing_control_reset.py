"""Reset and environment config of multielementwing_control setup_v1.

Before every episode the multielementwing moves to its home pose and
waits until it is there, the propellers stop and start again at their
preset speed, and the environment waits for the flow to settle. The home
pose is sent as the command that the driver maps through the bands back
onto it.
"""

from __future__ import annotations

from typing import Any

import pytest
from hydra import compose, initialize_config_module

from experiments.multielementwing_control.setup_v1.build_config import (
    PropellerLayout,
    build_env_config,
    build_propeller_layout,
    home_command,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from flowgames.environment.types import FlowGamesCmd

_LAYOUT = PropellerLayout(
    motor_ids=[8, 20],
    max_actuation_speed=[300.0, 300.0],
    reset_values=[-1.0, 1.0],
)
_HOME_VALUES = [0.1 * i - 0.5 for i in range(12)]


def _env_config(**overrides: Any) -> dict[str, Any]:
    """An env config with small test values."""
    values: dict[str, Any] = {
        "training_run_name": "run",
        "layout": _LAYOUT,
        "home_values": _HOME_VALUES,
        "max_episodes": 2,
        "max_steps_per_episode": 30,
        "reset_settle_s": 7.0,
        "experiment_name": "multielementwing_control",
    }
    values.update(overrides)
    return build_env_config(**values)


def _stages(config: dict[str, Any]) -> list[list[tuple[str, FlowGamesCmd]]]:
    """The reset stages of an env config."""
    return config["reset_spec"]


def _driver_coord(value: float, low: float, high: float) -> float:
    """The coordinate the driver sets for a command in [-1, 1]."""
    return low + (value + 1.0) / 2.0 * (high - low)


def test_reset_moves_home_then_restarts_the_flow_then_settles() -> None:
    """Home, propellers to zero, propellers to speed, settle; in that order."""
    stages = _stages(_env_config())
    targets = [[(node, cmd.command) for node, cmd in stage] for stage in stages]
    assert targets == [
        [(Nodes.MULTIELEMENTWING, "set_actuators")],
        [(Nodes.MOTORS, "set_actuators")],
        [(Nodes.MOTORS, "set_actuators")],
        [(Nodes.ENV, "sleep")],
    ], "The reset must home, stop and start the propellers, then settle"


def test_home_stage_waits_for_the_setup() -> None:
    """The home move is a blocking position command with the home values."""
    _, cmd = _stages(_env_config())[0][0]
    assert cmd.data == {
        "actuation_mode": "position",
        "values": _HOME_VALUES,
        "wait": True,
    }, "The episode must start only once the setup stands at home"


def test_propellers_stop_then_run_at_their_preset_speed() -> None:
    """First zeros, then the reset values, both in speed mode."""
    stages = _stages(_env_config())
    stop, run = stages[1][0][1].data, stages[2][0][1].data
    assert (stop["actuation_mode"], stop["values"]) == (
        "speed",
        [0.0, 0.0],
    ), "The propellers must stop first"
    assert (run["actuation_mode"], run["values"]) == (
        "speed",
        [-1.0, 1.0],
    ), "The propellers must restart at their preset speed"


def test_settle_waits_the_configured_time() -> None:
    """The last stage sleeps reset_settle_s seconds."""
    _, cmd = _stages(_env_config(reset_settle_s=12.5))[-1][0]
    assert cmd.data == {
        "duration": 12.5
    }, "The flow must settle for the configured time"


def test_env_config_commands_only_the_three_nodes() -> None:
    """Command topics name the multielementwing, propeller and filter nodes."""
    config = _env_config()
    assert config["command_topics"] == {
        Nodes.MULTIELEMENTWING: Topics.MULTIELEMENTWING_CMD,
        Nodes.MOTORS: Topics.MOTORS_CMD,
        Nodes.FILTER: Topics.FILTER_CMD,
    }, "Every node of the run gets lifecycle commands"
    assert (config["max_episodes"], config["max_steps_per_episode"]) == (
        2,
        30,
    ), "The episode count and length come from the arguments"


@pytest.mark.parametrize(
    ("coord", "low", "high"),
    [(0.3, 0.2, 0.4), (0.2, 0.2, 0.4), (0.4, 0.2, 0.4), (0.0, 0.0, 1.0)],
)
def test_home_command_maps_back_onto_the_home_pose(
    coord: float, low: float, high: float
) -> None:
    """Through the driver's band mapping the command lands on the home pose."""
    (value,) = home_command([coord], [low], [high])
    assert -1.0 <= value <= 1.0, "The command must be in [-1, 1]"
    assert _driver_coord(value, low, high) == pytest.approx(
        coord
    ), "The driver must set the home coordinate"


def test_home_command_of_a_zero_width_band_is_zero() -> None:
    """A coordinate held by its band gets the command 0."""
    assert home_command([0.3], [0.3], [0.3]) == [
        0.0
    ], "Any command holds a zero-width band; 0 is the neutral one"


def test_the_shipped_config_resets_to_its_home_pose() -> None:
    """The shipped home pose and bands give a reset that reaches home."""
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    wing = cfg.multielementwing
    command = home_command(wing.home_pose, wing.coord_min, wing.coord_max)
    reached = [
        _driver_coord(v, low, high)
        for v, low, high in zip(command, wing.coord_min, wing.coord_max)
    ]
    assert reached == pytest.approx(
        list(wing.home_pose)
    ), "Every reset must bring the setup back to the shipped home pose"
    layout = build_propeller_layout(
        prop_ids=list(cfg.propellers.prop_ids),
        prop_speeds_rpm=list(cfg.propellers.prop_speeds_rpm),
    )
    stages = _stages(_env_config(layout=layout, home_values=command))
    assert len(stages[2][0][1].data["values"]) == len(
        layout.motor_ids
    ), "The propeller reset addresses every preset motor"
