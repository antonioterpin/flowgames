"""Tests for the foil experiment's agent and reward (foil_control, setup_v1).

The agent sees the foil's measured joint angles and the load cell's lift
and drag, and commands the 7 joint targets; PPO trains on whole episodes
for the run's length. The reward is lift over drag by the very function
the offline optimum scores poses with, and refuses a step it has no finite
forces for. The agent's process launches through its registered launcher,
and the shipped config trains PPO on a mode the reward registry knows.
"""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1 import optimum
from experiments.foil_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
    build_ppo_agent_config,
)
from experiments.foil_control.setup_v1.configs.network import Nodes, Topics
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.foil_control.setup_v1.reward_fns import reward_fns
from flowgames.environment.state import FlowGamesEnvironmentState


def _ppo(**overrides: Any) -> dict[str, Any]:
    """PPO's config, with test settings unless overridden."""
    settings: dict[str, Any] = {
        "max_episodes": 4,
        "max_steps_per_episode": 300,
        "train_epochs_per_episode": 10,
        "train_batch_size": 64,
        "model_save_path": "run/model",
    }
    return build_ppo_agent_config(**{**settings, **overrides})


def _state(forces: Any) -> FlowGamesEnvironmentState:
    """An environment state whose latest forces are ``forces``."""
    measurements = {} if forces is None else {Topics.LOADCELL_FORCES: forces}
    return FlowGamesEnvironmentState(
        agents={}, latest_measurements=measurements
    )


def _composed() -> dict[str, Any]:
    """The run's shipped config, composed and resolved to a plain dict."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config")
    return cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True))


# --------------------------------------------------------------------- #
# What the agent sees and does
# --------------------------------------------------------------------- #
def test_the_agent_sees_the_joint_angles_and_the_forces() -> None:
    """One agent, scored by the run's mode; no previous action."""
    config = build_agents_config("lift_to_drag")

    assert set(config.agents) == {
        Agents.AGENT_0
    }, f"The run has one agent, got {set(config.agents)}"
    agent = config.agents[Agents.AGENT_0]
    assert agent.obs_spec == [
        Topics.FOIL_JOINT_ANGLES,
        Topics.LOADCELL_FORCES,
    ], f"The agent sees the joint angles and the forces, got {agent.obs_spec}"
    assert (
        agent.reward_fn == "lift_to_drag"
    ), f"The agent is scored by the run's mode, got {agent.reward_fn}"


def test_the_agent_commands_the_7_joint_targets() -> None:
    """7 angles and 2 forces in; 7 targets in [-1, 1] out, on the foil's."""
    wrapper = _ppo()["env_wrapper_config"]

    assert (wrapper["agent_id"], wrapper["env_node_name"]) == (
        Agents.AGENT_0,
        Nodes.ENV,
    ), f"The wrapper must speak for agent0 to the environment, got {wrapper}"
    assert wrapper["obs_shapes"] == {
        Topics.FOIL_JOINT_ANGLES: (7,),
        Topics.LOADCELL_FORCES: (2,),
    }, f"The observation is 7 angles and 2 forces, got {wrapper['obs_shapes']}"
    assert list(wrapper["obs_shapes"]) == (
        build_agents_config("lift_to_drag").agents[Agents.AGENT_0].obs_spec
    ), "The agent and the environment must agree on the observed topics"
    assert wrapper["action_descriptions"] == {
        Topics.FOIL_TARGET_ANGLES: {"type": "continuous", "size": 7}
    }, f"The action is 7 joint targets, got {wrapper['action_descriptions']}"


def test_ppo_trains_on_whole_episodes_for_the_runs_length() -> None:
    """Total timesteps are episodes x steps; the rest passes through."""
    config = _ppo(
        max_episodes=5,
        train_epochs_per_episode=7,
        train_batch_size=32,
        model_load_path="old/model",
        eval_only=True,
    )

    expected = {
        "total_timesteps": 5 * 300,
        "train_epochs_per_episode": 7,
        "train_batch_size": 32,
        "policy": "MlpPolicy",
        "model_save_path": "run/model",
        "model_load_path": "old/model",
        "eval_only": True,
    }
    got = {key: config.get(key) for key in expected}
    assert got == expected, f"Expected {expected}, got {got}"


# --------------------------------------------------------------------- #
# The reward
# --------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "forces",
    [[159.0, 9.9], [-1.4, 9.8], np.array([50.0, 0.4])],
    ids=["optimum", "neutral", "drag-floored"],
)
def test_the_reward_is_the_optimums_lift_to_drag(forces: Any) -> None:
    """The reward and the known answer agree on what lift over drag is."""
    lift, drag = (float(force) for force in forces)

    reward = reward_fns["lift_to_drag"](_state(forces))

    assert reward == optimum.lift_to_drag(
        lift, drag
    ), f"Forces {forces} must score {optimum.lift_to_drag(lift, drag)}"


def test_the_reward_floors_drag_at_1_mn() -> None:
    """A near-zero drag must not blow the reward up."""
    reward = reward_fns["lift_to_drag"](_state([50.0, 0.4]))

    assert reward == 50.0, f"Drag below 1 mN counts as 1 mN, got {reward}"


@pytest.mark.parametrize(
    "forces",
    [None, [math.nan, 9.9], [159.0, math.nan], [math.inf, 9.9]],
    ids=["missing", "lift-nan", "drag-nan", "lift-inf"],
)
def test_the_reward_refuses_a_step_without_finite_forces(forces: Any) -> None:
    """A broken chain stops the run rather than training PPO on NaN."""
    with pytest.raises(ValueError, match="forces"):
        reward_fns["lift_to_drag"](_state(forces))


# --------------------------------------------------------------------- #
# The agent's process
# --------------------------------------------------------------------- #
def test_the_agent_launches_through_its_registered_launcher() -> None:
    """agent0 runs PPO with the config it is given."""
    config = _ppo()

    process = build_process_configs(agent_type="ppo", agent_config=config)[
        Agents.AGENT_0
    ]

    assert process == {
        "type": "agent",
        "launch_fn_name": "launch_ppo_agent",
        "config": config,
    }, f"agent0 must launch PPO on its config, got {process}"
    assert callable(
        launcher_fns.get("launch_ppo_agent")
    ), "PPO's launcher must be registered"


def test_an_unknown_agent_type_is_refused() -> None:
    """Only the agents the experiment builds can run."""
    with pytest.raises(ValueError, match="sac"):
        build_process_configs(agent_type="sac", agent_config=_ppo())


# --------------------------------------------------------------------- #
# The shipped config
# --------------------------------------------------------------------- #
def test_the_shipped_config_trains_ppo_on_a_known_mode() -> None:
    """agent=ppo by default, and the mode names a registered reward."""
    config = _composed()

    assert (
        config["mode"] in reward_fns
    ), f"mode {config['mode']!r} must name a reward in {sorted(reward_fns)}"
    expected = {
        "type": "ppo",
        "max_episodes": 100,
        "train_epochs_per_episode": 10,
        "train_batch_size": 64,
        "load_model": None,
        "eval": False,
    }
    assert (
        config["agent"] == expected
    ), f"The PPO preset must be {expected}, got {config['agent']}"
