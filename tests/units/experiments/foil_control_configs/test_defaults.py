"""Foil defaults configuration tests."""

from __future__ import annotations

from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.shared.composition import load_shared_config
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ANGLE_DEFAULT_DEG,
    ActuatorConfigKstx06Plus,
)
from flowgames.sim_water_channel.laws import get_law

from .support import (
    _composed,
    _load_cell,
    _subscribers,
)


def test_the_propellers_publish_only_their_info() -> None:
    """The agent does not see the propellers: they publish no data topic."""
    published = NETWORK_CONFIG.get_publishers_for_node(Nodes.PROPELLERS)

    assert set(published) == {
        Topics.INFO
    }, f"The propellers must publish their info only, got {set(published)}"
    assert _subscribers(Nodes.PROPELLERS, Topics.INFO) == [
        (Nodes.ENV, "on_info")
    ], "The propellers' info must reach the environment"


def test_the_run_keeps_its_log_in_its_output_folder() -> None:
    """Storage is on, as drag_control's: every metric goes to log.jsonl."""
    config = _composed()

    assert config["storage"] == {
        "enabled": True
    }, f"Unexpected storage settings {config['storage']}"


def test_run_defaults_use_the_shared_actuator_configuration() -> None:
    """The experiment leaves joint limits and trip policy to the actuator."""
    config = _composed()
    foil = ActuatorConfigKstx06Plus.from_config(
        {**load_shared_config("kstx06plus"), **config["foil"]}
    )
    assert foil.on_overcurrent == "stop", "Trips must stop by default"
    assert foil.max_angle_deg == (JOINT_ANGLE_DEFAULT_DEG,) * len(
        FOIL_JOINT_NODES
    ), "Default joint limits"
    assert not {
        "on_overcurrent",
        "max_overcurrent_trips",
        "joint_range_deg",
        "trip_penalty",
    }.intersection(config), "Device defaults belong to the actuator"


def test_the_propellers_are_19_and_22_turning_opposite_ways() -> None:
    """propellers=foil by default: ID 19 at -300 RPM, ID 22 at +300 RPM."""
    propellers = _composed()["propellers"]

    assert propellers == {
        "prop_ids": [19, 22],
        "prop_speeds_rpm": [-300.0, 300.0],
        "actuator": {},
    }, f"The propellers must be 19 and 22 at -/+300 RPM, got {propellers}"


def test_the_channel_runs_foil_force_where_the_load_cell_reads() -> None:
    """The law reads the foil's push and writes what the load cell reads."""
    simulation = _composed()["simulation"]
    load_cell = _load_cell()

    assert get_law(simulation["law"]) is get_law(
        "foil_force"
    ), f"The channel must run foil_force, got {simulation['law']}"
    assert simulation["sensor_topics"] == [
        load_cell.sim_topic
    ], f"The law must write the load cell's {load_cell.sim_topic!r}"
    assert (
        simulation["sim_params"]["actuator_key"] == Nodes.FOIL
    ), "The law must read the shape the foil node pushes under its name"
    assert simulation["sim_params"]["update_hz"] == load_cell.sim_rate_hz, (
        "The channel must tick as often as the load cell reads it, got"
        f" {simulation['sim_params']['update_hz']}"
    )
