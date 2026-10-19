"""Tests for the foil experiment's wiring (foil_control, setup_v1).

The experiment's skeleton, before its agent: three nodes, the environment,
the simulated foil and the load cell, joined by six topics; the two device
processes, built from the shared device configs; the environment's config,
whose reset brings every joint home and lets the forces settle; and the
run's config, whose simulation block runs the foil_force law where the load
cell reads it, under the foil node's name, at the water speed the offline
optimum was found at.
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
from flowgames.actuation import launch_actuator
from flowgames.actuation.hw.kstx06plus.config import FOIL_JOINT_NODES
from flowgames.loadcell.load_cell import LoadCellConfig
from flowgames.loadcell.load_cell_launcher import (
    launch_load_cell,
    parse_load_cell_config,
)
from flowgames.sim_water_channel.laws import get_law


def _env_config(**overrides: Any) -> dict[str, Any]:
    """The environment's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "training_run_name": "foil_test_run",
        "max_episodes": 3,
        "max_steps_per_episode": 300,
        "reset_settle_s": 0.5,
        "experiment_name": "foil_control",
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
        agent_type="ppo", agent_config={"policy": "MlpPolicy"}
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


@pytest.mark.parametrize(
    ("node", "topic"),
    [(Nodes.FOIL, Topics.FOIL_CMD), (Nodes.LOADCELL, Topics.LOADCELL_CMD)],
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
    ("node", "launch_fn_name", "launch_fn", "shared"),
    [
        (Nodes.FOIL, "launch_actuator", launch_actuator, "kstx06plus"),
        (Nodes.LOADCELL, "launch_load_cell", launch_load_cell, "load_cell"),
    ],
)
def test_each_device_runs_on_its_shared_config(
    node: str, launch_fn_name: str, launch_fn: object, shared: str
) -> None:
    """The foil and the load cell are the shared devices, unchanged."""
    process = _processes()[node]

    assert (
        process["launch_fn_name"] == launch_fn_name
    ), f"{node} must launch with {launch_fn_name}, got {process}"
    assert (
        launcher_fns[launch_fn_name] is launch_fn
    ), f"{launch_fn_name} must be registered as the device's own launcher"
    assert process["config"] == load_shared_config(
        shared
    ), f"{node} must run on {shared}.yaml as it is, got {process['config']}"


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
def test_the_reset_brings_every_joint_home_then_settles() -> None:
    """Each joint to 0 deg, waiting until it lands; then the forces settle.

    Nothing else: no reset_simulation, since the law keeps no state over
    time, and no tare, which is only right with the flow off.
    """
    reset = _env_config(reset_settle_s=0.7)["reset_spec"]

    assert len(reset) == 2, f"The reset is two stages, got {reset}"
    ((node, home),) = reset[0]
    assert node == Nodes.FOIL, f"The first stage moves the foil, got {node}"
    assert (home.command, home.data) == (
        "set_actuators",
        {
            "actuation_mode": "position",
            "values": [0.0] * len(FOIL_JOINT_NODES),
            "wait": True,
        },
    ), f"Every joint must go to 0 deg in position mode and land, got {home}"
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
def test_an_episode_is_10_s_at_30_hz_after_a_short_settle() -> None:
    """300 steps; the simulated forces follow the shape within 0.1 s."""
    config = _composed()

    assert (
        config["max_steps_per_episode"] == 300
    ), f"An episode is 300 steps, got {config['max_steps_per_episode']}"
    assert (
        config["reset_settle_s"] == 0.5
    ), f"The reset settles for 0.5 s, got {config['reset_settle_s']}"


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
