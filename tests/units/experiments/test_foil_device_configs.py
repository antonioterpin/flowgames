"""Shared foil and load-cell configuration tests.

Parse the shipped settings through the runtime parsers and check joint
identity, limits, calibration, averaging, feedback rates and unknown keys.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import MagicMock

import goggles as gg
import pytest

from experiments.shared.composition import load_shared_config
from flowgames.actuation.actuator import get_actuator_config_from_dict
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ACCELERATION_LIMIT_DEG_S2,
    JOINT_ANGLE_DEFAULT_DEG,
    JOINT_MOUNTING_SIGNS,
    JOINT_VELOCITY_LIMIT_DEG_S,
    ActuatorConfigKstx06Plus,
)
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.load_cell_launcher import parse_load_cell_config

# The agent sees the joints and the forces 30 times a second.
_AGENT_HZ = 30


@pytest.fixture
def logger(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Catches what the parsers log, the dropped-key warning included."""
    log = MagicMock()
    monkeypatch.setattr(gg, "get_logger", lambda *a, **k: log)
    return log


def _foil() -> ActuatorConfigKstx06Plus:
    """The joints' config, parsed as a run parses it."""
    config = get_actuator_config_from_dict(load_shared_config("kstx06plus"))
    assert isinstance(
        config, ActuatorConfigKstx06Plus
    ), f"kstx06plus.yaml must build a KSTX06plus config, got {config!r}"
    return config


def _load_cell() -> LoadCellConfig:
    """The load cell's config, parsed as a run parses it."""
    return parse_load_cell_config(load_shared_config("load_cell"))


def test_the_foil_is_its_seven_joints_in_position_mode() -> None:
    """Joint N is node 100+N, joint 1 first; the joints only take angles."""
    foil = _foil()

    assert (
        foil.joint_nodes == FOIL_JOINT_NODES
    ), f"The joints must be nodes 101 to 107 in order, got {foil.joint_nodes}"
    assert (
        foil.actuation_mode == "position"
    ), f"The joints must run in position mode, got {foil.actuation_mode}"


def test_each_joint_gets_its_mounting_sign_though_the_file_names_none() -> None:
    """A sign written in the file could mirror a joint without any error."""
    assert "joint_signs" not in load_shared_config(
        "kstx06plus"
    ), "kstx06plus.yaml must leave joint_signs to the config"
    signs = _foil().joint_signs
    assert (
        signs == JOINT_MOUNTING_SIGNS
    ), f"Each joint must get its mounting sign, got {signs}"


def test_the_joints_limits_are_the_defaults() -> None:
    """±1 is the default ±5 deg, as in the offline search, at full speed.

    A run widens the travel itself, up to the 10 deg ceiling; the shared
    config leaves it at its default.
    """
    foil = _foil()

    for field, expected in (
        ("max_angle_deg", JOINT_ANGLE_DEFAULT_DEG),
        ("max_velocity_deg_s", JOINT_VELOCITY_LIMIT_DEG_S),
        ("max_acceleration_deg_s2", JOINT_ACCELERATION_LIMIT_DEG_S2),
    ):
        assert getattr(foil, field) == (expected,) * len(FOIL_JOINT_NODES), (
            f"Every joint's {field} must be {expected}, got"
            f" {getattr(foil, field)}"
        )


def test_the_load_cell_is_node_108_with_the_setups_noise() -> None:
    """The physical setup at rest: about 0.7 mN on lift, 1.2 mN on drag."""
    load_cell = _load_cell()

    assert load_cell.node == 108, f"The load cell is node 108, got {load_cell}"
    assert load_cell.sim_noise_mn == (0.7, 1.2), (
        "The simulated load cell must add the physical setup's noise, got"
        f" {load_cell.sim_noise_mn}"
    )


def test_the_load_cell_tares_at_startup_for_5_s() -> None:
    """Every device is ready before the run starts the flow: the tare first.

    The node tares when it starts and only then reports ready; the
    environment starts the propellers in its first reset, after every
    device is ready. The 5 s settle is the tare's, with the flow off.
    """
    load_cell = _load_cell()

    assert (
        load_cell.tare_at_startup is True
    ), "The load cell must tare when it starts, before the flow"
    assert (
        load_cell.tare_settle_s == 5.0
    ), f"The startup tare settles for 5 s, got {load_cell.tare_settle_s}"


def test_the_load_cell_averages_its_last_100_readings() -> None:
    """About the last second of forces: the node sends 100 a second.

    The agent sees the forces 30 times a second; each is the mean of the
    node's last 100 readings, so one reading's noise does not set a step's
    lift over drag.
    """
    load_cell = _load_cell()

    assert load_cell.filter_configs == [
        gg.filters.FilterConfig("AverageFilter", {"window_size": 100})
    ], (
        "The load cell must average its last 100 readings, got"
        f" {load_cell.filter_configs}"
    )


@pytest.mark.parametrize(
    ("name", "publish_key"),
    [("kstx06plus", "publish_feedback"), ("load_cell", "publish_forces")],
)
def test_both_publish_at_the_agents_rate(name: str, publish_key: str) -> None:
    """The joint angles and the forces reach the agent 30 times a second."""
    config = load_shared_config(name)

    assert config.get(publish_key) is True, f"{name}.yaml must publish"
    assert (
        config.get("sampling_hz") == _AGENT_HZ
    ), f"{name}.yaml must publish at {_AGENT_HZ} Hz, got {config}"


def test_the_joints_and_the_load_cell_share_one_bus() -> None:
    """The load cell is a node on the joints' CAN bus."""
    foil, load_cell = _foil(), _load_cell()

    assert (foil.channel, foil.bitrate) == (
        load_cell.channel,
        load_cell.bitrate,
    ), (
        f"Joints on channel {foil.channel} at {foil.bitrate}, load cell on"
        f" {load_cell.channel} at {load_cell.bitrate}: one bus, one setting"
    )


@pytest.mark.parametrize("parse", [_foil, _load_cell], ids=["foil", "cell"])
def test_neither_file_has_a_key_its_parser_would_drop(
    parse: Callable[[], object], logger: MagicMock
) -> None:
    """A dropped key loads its default without a trace, but for a warning."""
    parse()

    assert not logger.warning.called, (
        "A key would be dropped: "
        f"{[c.args[0] for c in logger.warning.call_args_list]}"
    )
