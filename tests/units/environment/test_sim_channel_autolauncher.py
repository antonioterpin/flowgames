"""Tests for automatic simulated water channel environment wiring."""

from __future__ import annotations

from typing import Any

from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

import flowgames.environment.env as env_module
from flowgames.agents.types import AgentsConfig
from flowgames.environment.env import FlowGamesEnvironment
from flowgames.environment.utils import config_validation


def _update_state(
    sim_params: dict[str, Any],
    actuators: dict[str, Any],
    sensors: dict[str, Any],
    state: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    return sensors, state


def _noop_launcher(*_: Any, **__: Any) -> None:
    return None


def test_sim_channel_autowires_command_and_info_topics(
    pick_free_port: Any,
    monkeypatch: Any,
) -> None:
    """Simulation config adds the channel node and env lifecycle topics."""
    monkeypatch.setattr(env_module, "RUN_ON_HARDWARE", False)

    agents_config = AgentsConfig(
        obs_barrier=False,
        env_agent_rpc_port=pick_free_port(),
        env_agent_server_name="test_env_agent",
        agents={},
    )
    network_config = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=pick_free_port(), host="127.0.0.1"),
            "actuator": TinyNodeDescription(
                port=pick_free_port(), host="127.0.0.1"
            ),
        },
        connections={
            "env": {
                "actuator.command": (
                    TinySubscription(actor="actuator", cb_name="on_cmd"),
                ),
            },
            "actuator": {
                "system.info": (
                    TinySubscription(actor="env", cb_name="on_info"),
                ),
            },
        },
    )
    config = {
        "env_node_name": "env",
        "command_topics": {
            "actuator": "actuator.command",
        },
        "reset_spec": [],
        "info_topic": "system.info",
        "first_episode_number": 0,
        "experiment": "test",
        "training_run_name": "test",
        "use_wandb": False,
        "simulation": {
            "sim_channel_config": {
                "name": "sim_water_channel",
                "cmd_topic": "sim_water_channel.command",
                "info_topic": "system.info",
                "sensor_publish_hz": {
                    "sim.sensor": 20.0,
                },
            },
            "update_state_fn": _update_state,
        },
    }
    process_configs = {
        "actuator": {
            "type": "actuator",
            "launch_fn_name": "launch_actuator",
            "config": {
                "sim_connections": [
                    {
                        "name": "actuator.output",
                        "direction": "to_sim",
                        "cb_name": "on_actuator_output",
                    },
                    {
                        "name": "sim.sensor",
                        "direction": "from_sim",
                        "cb_name": "on_sim_sensor",
                    },
                ],
            },
        },
    }
    launcher_fns = {"launch_actuator": _noop_launcher}

    config, process_configs, launcher_fns, network_config = (
        FlowGamesEnvironment._configure_simulation_if_needed(
            config=config,
            process_configs=process_configs,
            launcher_fns=launcher_fns,
            network_config=network_config,
        )
    )

    config_validation(
        config,
        agents_config,
        network_config,
        process_configs,
        launcher_fns,
        reward_fns={"reward": _noop_launcher},
    )

    assert (
        process_configs["sim_water_channel"]["config"]["info_topic"]
        == "system.info"
    ), "The channel node must be told which topic carries env lifecycle info."
    assert (
        config["command_topics"]["sim_water_channel"]
        == "sim_water_channel.command"
    ), "The env must know which topic commands the channel."

    env_publishers = network_config.get_publishers_for_node("env")
    assert (
        env_publishers["sim_water_channel.command"][0].actor
        == "sim_water_channel"
    ), "The env's command topic must be subscribed by the channel."
    assert (
        env_publishers["sim_water_channel.command"][0].cb_name == "on_cmd"
    ), "Channel commands must land on the channel's on_cmd."

    channel_publishers = network_config.get_publishers_for_node(
        "sim_water_channel"
    )
    assert (
        channel_publishers["system.info"][0].actor == "env"
    ), "The channel's info topic must be subscribed by the env."
    assert (
        channel_publishers["system.info"][0].cb_name == "on_info"
    ), "Channel info must land on the env's on_info."

    channel_subscribers = network_config.get_subscribers_for_node(
        "sim_water_channel"
    )
    assert (
        channel_subscribers["actuator.output"] == "on_actuator_output"
    ), "The channel must consume the actuator output topic."
    assert (
        channel_subscribers["sim_water_channel.command"] == "on_cmd"
    ), "The channel must consume its own command topic."


def test_update_network_for_sim_uses_channel_config_topics(
    pick_free_port: Any,
) -> None:
    """Network lifecycle edges are sourced from sim_channel_config."""
    base_network = TinyNetworkConfig(
        nodes={
            "env": TinyNodeDescription(port=pick_free_port(), host="127.0.0.1"),
        },
        connections={},
    )
    config = {
        "env_node_name": "env",
        "command_topics": {
            "sim_water_channel": "wrong.command",
        },
        "info_topic": "wrong.info",
    }
    process_configs = {
        "sim_water_channel": {
            "type": "channel",
            "launch_fn_name": "launch_sim_water_channel",
            "config": {
                "name": "sim_water_channel",
                "cmd_topic": "sim.command",
                "info_topic": "sim.info",
            },
        },
    }

    network_config = FlowGamesEnvironment._update_network_for_sim(
        config=config,
        process_configs=process_configs,
        channel_name="sim_water_channel",
        network_config=base_network,
    )

    env_publishers = network_config.get_publishers_for_node("env")
    assert "sim.command" in env_publishers, (
        "The command topic must come from sim_channel_config, got"
        f" {list(env_publishers)}"
    )
    assert "wrong.command" not in env_publishers, (
        "No other config may supply the command topic, got"
        f" {list(env_publishers)}"
    )
    assert (
        env_publishers["sim.command"][0].actor == "sim_water_channel"
    ), "The configured command topic must be subscribed by the channel."
    assert (
        env_publishers["sim.command"][0].cb_name == "on_cmd"
    ), "Channel commands must land on the channel's on_cmd."

    channel_publishers = network_config.get_publishers_for_node(
        "sim_water_channel"
    )
    assert "sim.info" in channel_publishers, (
        "The info topic must come from sim_channel_config, got"
        f" {list(channel_publishers)}"
    )
    assert "wrong.info" not in channel_publishers, (
        "No other config may supply the info topic, got"
        f" {list(channel_publishers)}"
    )
    assert (
        channel_publishers["sim.info"][0].actor == "env"
    ), "The configured info topic must be subscribed by the env."
    assert (
        channel_publishers["sim.info"][0].cb_name == "on_info"
    ), "Channel info must land on the env's on_info."
