"""Tests for the drag_control viewer wiring.

The viewer mirrors the open-loop pattern: ``viewer=true`` registers one
more agent on the environment -- async on observations and actions, and
non-acting -- whose panels are generated from the setup's layout. The
run registers it on per-run registry copies, so the module-level
launcher and reward registries survive a multirun unchanged.
"""

from __future__ import annotations

from typing import Any

import pytest

from experiments.drag_control.setup_v0.build_config import (
    build_env_config as build_env_config_v0,
)
from experiments.drag_control.setup_v0.build_config import (
    build_viewer_config as build_viewer_config_v0,
)
from experiments.drag_control.setup_v0.configs.agents import (
    build_agents_config,
)
from experiments.drag_control.setup_v0.launcher_fns import launcher_fns
from experiments.drag_control.setup_v0.reward_fns import reward_fns
from experiments.drag_control.setup_v1.build_config import (
    build_env_config as build_env_config_v1,
)
from experiments.drag_control.setup_v1.build_config import (
    build_viewer_config as build_viewer_config_v1,
)
from experiments.shared.composition import load_shared_config
from experiments.shared.motor_layout import build_motor_layout
from experiments.shared.viewer import (
    VIEWER_AGENT_ID,
    maybe_add_viewer,
    select_viewer_views,
)


def test_named_views_select_flow_without_torque_or_motors() -> None:
    """The selected views determine the viewer's required observations."""
    layout = build_motor_layout(
        prop_ids=[20],
        prop_speeds_rpm=[200],
        cylinder_ids=[3, 4, 5],
        cylinder_max_rpm=150,
    )
    config = build_viewer_config_v1(layout, views=["flow"])
    assert config["panels"] == [], "Unselected views must add no panels."
    assert [stream["topic"] for stream in config["streams"]] == [
        "vision.flow"
    ], "The flow view must require only the flow topic."


def test_named_views_allow_new_groups_and_preserve_input() -> None:
    """An experiment extends the groups without changing the builder."""
    config = {
        "views": {
            "reward": {"panels": [{"name": "Reward"}]},
            "error": {"panels": [{"name": "Error"}]},
        }
    }
    selected = select_viewer_views(config, ["error", "reward"])
    assert [panel["name"] for panel in selected["panels"]] == [
        "Error",
        "Reward",
    ], "Views must follow the caller's display order."
    selected["panels"][0]["name"] = "Changed"
    assert (
        config["views"]["error"]["panels"][0]["name"] == "Error"
    ), "Composing a viewer must not change a reusable group."
    assert (
        select_viewer_views(config, [])["panels"] == []
    ), "An empty selection must produce no panels."


@pytest.mark.parametrize(
    ("views", "message"),
    [(["unknown"], "Unknown"), (["flow", "flow"], "duplicates")],
)
def test_named_views_reject_invalid_selections(views, message) -> None:
    """Typos and duplicate views fail before the viewer starts."""
    with pytest.raises(ValueError, match=message):
        select_viewer_views({"views": {"flow": {}}}, views)


def test_v0_viewer_overlays_the_cylinder_on_the_maxon_cap() -> None:
    """The v0 panels are torque plus one attributable cylinder overlay."""
    config = build_viewer_config_v0()

    assert (
        config["port"] == 9925
    ), "The viewer must serve on the protocol's fixed port."
    panels = {panel["name"]: panel for panel in config["panels"]}
    assert set(panels) == {
        "Torque",
        "Cylinder",
    }, "v0 shows torque and the cylinder; the propellers publish nothing."

    commanded, measured = panels["Cylinder"]["series"]
    max_rpm = float(load_shared_config("maxon")["max_actuation_speed"])
    assert (
        commanded["scale"] == max_rpm
    ), "The normalized command must be scaled onto the RPM axis."
    assert measured["scale"] == 1.0, "The measured speed is already in RPM."
    assert (
        commanded["node"] == "environment"
    ), "The commanded series reads the env's cached action."


def test_v1_viewer_gives_every_motor_a_panel() -> None:
    """Cylinders overlay command on feedback; props plot feedback alone."""
    layout = build_motor_layout(
        prop_ids=[19, 20],
        prop_speeds_rpm=[300.0, -300.0],
        cylinder_ids=[1, 2],
        cylinder_max_rpm=150.0,
    )
    config = build_viewer_config_v1(layout)

    panels = [panel["name"] for panel in config["panels"]]
    assert panels == [
        "Torque",
        "cylinder 1",
        "cylinder 2",
        "propeller 19",
        "propeller 20",
    ], "Each motor of the layout must get a panel, cylinders first."

    by_name = {panel["name"]: panel for panel in config["panels"]}
    for position, name in enumerate(["cylinder 1", "cylinder 2"]):
        series = by_name[name]["series"]
        assert [entry["label"] for entry in series] == [
            "commanded",
            "measured",
        ], "A cylinder is agent-commanded, so its command is attributable."
        assert all(
            entry["index"] == position for entry in series
        ), "Series indices must follow the cylinders-first motor order."
        assert (
            series[0]["scale"] == 150.0
        ), "The cylinder command must be scaled by the config's max RPM."
    for position, name in enumerate(["propeller 19", "propeller 20"], 2):
        series = by_name[name]["series"]
        assert [entry["label"] for entry in series] == ["measured"], (
            "A propeller is never commanded during an episode, so its "
            "panel plots the measured speed alone."
        )
        assert (
            series[0]["index"] == position
        ), "Series indices must follow the cylinders-first motor order."


def test_maybe_add_viewer_leaves_the_module_registries_alone() -> None:
    """The viewer lands on per-run copies, not the shared registries."""
    process_configs: dict[str, dict[str, Any]] = {}
    launcher_before = dict(launcher_fns)
    rewards_before = dict(reward_fns)

    launcher_run, rewards_run, obs_spec, reward_key = maybe_add_viewer(
        build_viewer_config_v0(),
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
    )

    assert (
        launcher_fns == launcher_before
    ), "A multirun shares the module launcher registry; runs must not grow it."
    assert (
        reward_fns == rewards_before
    ), "A multirun shares the module reward registry; runs must not grow it."
    assert (
        VIEWER_AGENT_ID in process_configs
    ), "The viewer must be registered as one more process."
    assert (
        process_configs[VIEWER_AGENT_ID]["type"] == "agent"
    ), "The viewer joins as an agent, not a component."
    assert reward_key is not None, "The viewer must get a reward key."
    assert rewards_run[reward_key](None) == 0.0, (
        "The viewer must carry the zero reward: it displays and never "
        "optimizes."
    )
    assert obs_spec is not None, "The viewer must get an obs spec."
    assert {
        "topic": "torque.filtered",
        "include_age": False,
    } in obs_spec, (
        "The viewer's obs spec must carry the topics its panels stream."
    )
    assert set(launcher_run) - set(
        launcher_before
    ), "The run's registry copy must gain the viewer launcher."


def test_maybe_add_viewer_disabled_is_a_no_op() -> None:
    """Without a viewer config only the registry copies are returned."""
    process_configs: dict[str, dict[str, Any]] = {}
    launcher_run, rewards_run, obs_spec, reward_key = maybe_add_viewer(
        None,
        process_configs=process_configs,
        launcher_fns=launcher_fns,
        reward_fns=reward_fns,
    )
    assert not process_configs, "Disabled must register no process."
    assert obs_spec is None, "Disabled must yield no obs spec."
    assert reward_key is None, "Disabled must yield no reward key."
    assert launcher_run == dict(
        launcher_fns
    ), "The run still gets a launcher-registry copy for the environment."
    assert rewards_run == dict(
        reward_fns
    ), "The run still gets a reward-registry copy for the environment."


def test_agents_config_gains_an_async_nonblocking_viewer() -> None:
    """The viewer agent is fully async and rides the given reward key."""
    agents_config = build_agents_config(
        frozenset({"torque.filtered"}),
        viewer_obs_spec=[{"topic": "torque.filtered", "include_age": False}],
        viewer_reward_key="viewer__zero_reward",
    )

    viewer = agents_config.agents[VIEWER_AGENT_ID]
    assert viewer.async_obs, (
        "The viewer is a display loop; an obs barrier it joined would "
        "stall the training agent."
    )
    assert viewer.async_actions, (
        "The viewer never acts; an action barrier it joined would stall "
        "the training agent."
    )
    assert (
        viewer.reward_fn == "viewer__zero_reward"
    ), "The viewer must ride the zero-reward key it was registered with."
    assert viewer.obs_spec == [
        {"topic": "torque.filtered", "include_age": False}
    ], "The viewer observes exactly what its panels stream."


def test_v0_environment_config_does_not_register_a_viewer() -> None:
    """Building the environment config does not mutate agent wiring."""
    build_env_config_v0(
        training_run_name="ppo-test",
        max_episodes=2,
        max_steps_per_episode=10,
        prop_baseline=0.23,
        reset_settle_s=0.0,
        experiment_name="drag_control_v0",
        reset_sim=False,
        vision_required=False,
    )
    without = build_agents_config(frozenset({"torque.filtered"}))
    assert (
        VIEWER_AGENT_ID not in without.agents
    ), "Without a viewer spec the agents config must stay single-agent."


def test_v1_environment_config_builds_for_the_motor_layout() -> None:
    """The environment reset config accepts the resolved motor layout."""
    layout = build_motor_layout(
        prop_ids=[19],
        prop_speeds_rpm=[300.0],
        cylinder_ids=[1],
        cylinder_max_rpm=150.0,
    )

    config = build_env_config_v1(
        training_run_name="layout-test",
        layout=layout,
        max_episodes=2,
        max_steps_per_episode=10,
        reset_settle_s=0.0,
        experiment_name="drag_control_v1",
        reset_sim=False,
        vision_required=False,
    )
    assert (
        config["max_steps_per_episode"] == 10
    ), "The configured episode step limit must be preserved."


def test_agents_config_rejects_a_spec_without_a_reward_key() -> None:
    """A viewer spec without its reward key is a wiring bug, not a run."""
    with pytest.raises(ValueError, match="together"):
        build_agents_config(
            frozenset({"torque.filtered"}),
            viewer_obs_spec=[
                {"topic": "torque.filtered", "include_age": False}
            ],
        )
