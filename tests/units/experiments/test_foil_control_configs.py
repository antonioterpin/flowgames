"""Tests for foil-control process and environment configuration.

Cover shared device overrides, topics, launchers, propeller commands, reset
behavior and simulation settings.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import optimum
from experiments.foil_control.setup_v1.build_config import build_env_config
from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
from flowgames.actuation import launch_actuator
from flowgames.actuation.hw.kstx06plus.config import (
    FOIL_JOINT_NODES,
    JOINT_ANGLE_DEFAULT_DEG,
    ActuatorConfigKstx06Plus,
)
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.load_cell_launcher import (
    launch_load_cell,
    parse_load_cell_config,
)
from flowgames.sim_water_channel.laws import get_law

# Two propellers turning opposite ways, at different speeds, so a swapped
# ID, speed or sign shows.
_PROPELLERS = build_motor_layout(
    prop_ids=[19, 22],
    prop_speeds_rpm=[-300.0, 250.0],
    cylinder_ids=[],
    cylinder_max_rpm=0.0,
)


def _env_config(**overrides: Any) -> dict[str, Any]:
    """The environment's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "training_run_name": "foil_test_run",
        "max_episodes": 3,
        "max_steps_per_episode": 300,
        "reset_settle_s": 0.5,
        "experiment_name": "foil_control",
        "propellers": _PROPELLERS,
    }
    return build_env_config(**{**settings, **overrides})


def _composed() -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


def _subscribers(publisher: str, topic: str) -> list[tuple[str, str]]:
    """Who hears ``topic`` from ``publisher``, and on which callback."""
    subscriptions = NETWORK_CONFIG.get_publishers_for_node(publisher)
    return [(s.actor, s.cb_name) for s in subscriptions.get(topic, [])]


def _processes() -> dict[str, dict[str, Any]]:
    """The run's processes, with a PPO agent."""
    return build_process_configs(
        agent_type="ppo",
        agent_config={"policy": "MlpPolicy"},
        propellers=_PROPELLERS,
        foil_config={
            **load_shared_config("kstx06plus"),
            "on_overcurrent": "continue",
            "max_overcurrent_trips": 2,
            "max_angle_deg": 7.5,
        },
    )


def _load_cell() -> LoadCellConfig:
    """The load cell's config, as its process parses it."""
    return parse_load_cell_config(_processes()[Nodes.LOADCELL]["config"])


# --------------------------------------------------------------------- #
# The network
# --------------------------------------------------------------------- #
def test_the_targets_go_to_the_foil_alone() -> None:
    """The environment's 7 joint targets reach the foil's actuation."""
    heard = _subscribers(Nodes.ENV, Topics.FOIL_TARGET_ANGLES)

    assert heard == [
        (Nodes.FOIL, "on_actuation_command")
    ], f"Only the foil may take the targets, got {heard}"


@pytest.mark.parametrize(
    ("node", "topic"),
    [
        (Nodes.FOIL, Topics.FOIL_JOINT_ANGLES),
        (Nodes.LOADCELL, Topics.LOADCELL_FORCES),
    ],
)
def test_each_device_publishes_one_topic_to_the_environment(
    node: str, topic: str
) -> None:
    """Both launchers refuse a node with more than one data topic."""
    published = NETWORK_CONFIG.get_publishers_for_node(node)

    assert set(published) == {
        topic,
        Topics.INFO,
    }, f"{node} must publish {topic} and its info only, got {set(published)}"
    assert [s.actor for s in published[topic]] == [
        Nodes.ENV
    ], f"{topic} must reach the environment alone"
    assert _subscribers(node, Topics.INFO) == [
        (Nodes.ENV, "on_info")
    ], f"{node}'s info must reach the environment"


def test_the_propellers_publish_only_their_info() -> None:
    """The agent does not see the propellers: they publish no data topic."""
    published = NETWORK_CONFIG.get_publishers_for_node(Nodes.PROPELLERS)

    assert set(published) == {
        Topics.INFO
    }, f"The propellers must publish their info only, got {set(published)}"
    assert _subscribers(Nodes.PROPELLERS, Topics.INFO) == [
        (Nodes.ENV, "on_info")
    ], "The propellers' info must reach the environment"


@pytest.mark.parametrize(
    ("node", "topic"),
    [
        (Nodes.FOIL, Topics.FOIL_CMD),
        (Nodes.LOADCELL, Topics.LOADCELL_CMD),
        (Nodes.PROPELLERS, Topics.PROPELLERS_CMD),
    ],
)
def test_the_environment_commands_each_device_on_its_own_topic(
    node: str, topic: str
) -> None:
    """Episode starts and stops, and the reset, reach each device."""
    assert _subscribers(Nodes.ENV, topic) == [
        (node, "on_cmd")
    ], f"{topic} must reach {node}'s on_cmd"
    assert (
        _env_config()["command_topics"].get(node) == topic
    ), f"The environment must command {node} on {topic}"


# --------------------------------------------------------------------- #
# The processes
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("node", "launch_fn_name", "launch_fn", "shared", "run_settings"),
    [
        (
            Nodes.FOIL,
            "launch_actuator",
            launch_actuator,
            "kstx06plus",
            {
                "on_overcurrent": "continue",
                "max_overcurrent_trips": 2,
                "max_angle_deg": 7.5,
            },
        ),
        (
            Nodes.LOADCELL,
            "launch_load_cell",
            launch_load_cell,
            "load_cell",
            {},
        ),
    ],
)
def test_each_device_runs_on_its_shared_config(
    node: str,
    launch_fn_name: str,
    launch_fn: object,
    shared: str,
    run_settings: dict[str, Any],
) -> None:
    """The foil and the load cell are the shared devices.

    The foil takes only the run's over-current settings and its joint
    range on top.
    """
    process = _processes()[node]

    assert (
        process["launch_fn_name"] == launch_fn_name
    ), f"{node} must launch with {launch_fn_name}, got {process}"
    assert (
        launcher_fns[launch_fn_name] is launch_fn
    ), f"{launch_fn_name} must be registered as the device's own launcher"
    expected = {**load_shared_config(shared), **run_settings}
    assert (
        process["config"] == expected
    ), f"{node} must run on {shared}.yaml plus {run_settings}, got {process}"


def test_an_agent_that_measures_gives_the_load_cell_its_raw_log() -> None:
    """The load cell's shared config, plus where to log every reading."""
    process = build_process_configs(
        agent_type="beacon",
        agent_config={},
        propellers=_PROPELLERS,
        on_overcurrent="stop",
        max_overcurrent_trips=3,
        joint_range_deg=5.0,
        wall_limit_mm=25.0,
        load_cell_raw_log="out/loadcell_raw.csv",
    )[Nodes.LOADCELL]

    expected = {
        **load_shared_config("load_cell"),
        "raw_log_path": "out/loadcell_raw.csv",
    }
    assert (
        process["config"] == expected
    ), f"load_cell.yaml plus the raw log, got {process['config']}"


def test_the_propellers_run_on_the_shared_myactuator_config() -> None:
    """Their IDs and full-scale speeds join myactuator.yaml; nothing else.

    Their speeds are logged, not published: no one subscribes to them.
    """
    process = _processes()[Nodes.PROPELLERS]

    assert (
        process["launch_fn_name"] == "launch_actuator"
    ), f"The propellers must launch as an actuator, got {process}"
    expected = {
        **load_shared_config("myactuator"),
        "motor_ids": [19, 22],
        "max_actuation_speed": [300.0, 250.0],
        "publish_feedback": False,
    }
    assert (
        process["config"] == expected
    ), f"Expected {expected}, got {process['config']}"


def test_every_process_has_its_launcher_and_every_device_a_node() -> None:
    """The environment spawns each process by name and launcher.

    The devices talk over the network; an agent talks to the environment
    over its own RPC, so it is no network node.
    """
    for name, process in _processes().items():
        assert (
            process["launch_fn_name"] in launcher_fns
        ), f"{name}'s launcher must be registered"
        if process["type"] != "agent":
            assert (
                name in NETWORK_CONFIG.nodes
            ), f"{name} must be a network node"


# --------------------------------------------------------------------- #
# The environment's config
# --------------------------------------------------------------------- #
def test_the_reset_brings_the_joints_home_holds_the_flow_then_settles() -> None:
    """Joints to 0 deg and propellers to their speeds; then a settle.

    The first reset comes only once every device is ready, the load cell's
    startup tare included, so the flow starts after the tare. Later resets
    send the same speeds, so the flow keeps running. The load cell is not
    tared again.
    """
    reset = _env_config(reset_settle_s=0.7)["reset_spec"]

    assert len(reset) == 2, f"The reset is two stages, got {reset}"
    commands = dict(reset[0])
    assert set(commands) == {
        Nodes.FOIL,
        Nodes.PROPELLERS,
    }, f"The first stage commands the foil and the propellers, got {commands}"
    home = commands[Nodes.FOIL]
    assert (home.command, home.data) == (
        "set_actuators",
        {
            "actuation_mode": "position",
            "values": [0.0] * len(FOIL_JOINT_NODES),
            "wait": True,
        },
    ), f"Every joint must go to 0 deg in position mode and land, got {home}"
    flow = commands[Nodes.PROPELLERS]
    assert (flow.command, flow.data) == (
        "set_actuators",
        {"actuation_mode": "speed", "values": [-1.0, 1.0], "wait": False},
    ), f"Each propeller must run at its full-scale speed, signed, got {flow}"
    ((node, settle),) = reset[1]
    assert (node, settle.command, settle.data) == (
        Nodes.ENV,
        "sleep",
        {"duration": 0.7},
    ), f"The environment must then wait reset_settle_s, got {settle}"


def test_the_episode_settings_reach_the_environment() -> None:
    """The run's identity and length, as the environment reads them."""
    config = _env_config(max_episodes=4, max_steps_per_episode=123)

    expected = {
        "env_node_name": Nodes.ENV,
        "info_topic": Topics.INFO,
        "experiment": "foil_control",
        "training_run_name": "foil_test_run",
        "max_episodes": 4,
        "max_steps_per_episode": 123,
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


# --------------------------------------------------------------------- #
# The run's config
# --------------------------------------------------------------------- #
def test_default_episode_length_and_reset_settle() -> None:
    """Pin the default episode step budget and reset settling duration."""
    config = _composed()

    assert (
        config["max_steps_per_episode"] == 1800
    ), f"An episode is 1800 steps, got {config['max_steps_per_episode']}"
    assert (
        config["reset_settle_s"] == 60.0
    ), f"The reset settles for 60 s, got {config['reset_settle_s']}"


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


def test_the_run_and_its_known_answer_share_one_water_speed() -> None:
    """The offline optimum is the run's only if found at the run's speed."""
    speed = _composed()["simulation"]["sim_params"]["water_speed_m_s"]

    assert speed == optimum.WATER_SPEED_M_S, (
        f"The run's water speed {speed} must be the optimum's"
        f" {optimum.WATER_SPEED_M_S}"
    )
