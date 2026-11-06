"""Foil network configuration tests."""

from __future__ import annotations

import pytest

from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns

from .support import (
    _env_config,
    _processes,
    _subscribers,
)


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
