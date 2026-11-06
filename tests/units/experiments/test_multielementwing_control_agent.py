"""Dreamer agent config of multielementwing_control setup_v1."""

from __future__ import annotations

from typing import Any, cast

import pytest
from hydra import compose, initialize_config_module
from omegaconf import DictConfig, OmegaConf

from experiments.multielementwing_control.setup_v1.build_config import (
    build_propeller_layout,
)
from experiments.multielementwing_control.setup_v1.configs import (
    dreamer_agent,
)
from experiments.multielementwing_control.setup_v1.configs.agents import (
    Agents,
    build_agents_config,
)
from experiments.multielementwing_control.setup_v1.configs.network import (
    Nodes,
    Topics,
)
from experiments.multielementwing_control.setup_v1.filters import (
    observation_names,
)
from experiments.multielementwing_control.setup_v1.process_configs import (
    build_process_configs,
)
from experiments.multielementwing_control.setup_v1.reward_fns import (
    build_reward_fns,
)
from experiments.shared.agents.dreamer.utils import input_checks


def _compose(overrides: list[str] | None = None) -> DictConfig:
    """The shipped Hydra config, with optional overrides."""
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        return compose(config_name="config", overrides=overrides or [])


def _agent_config(**overrides: Any) -> dict[str, Any]:
    """A Dreamer agent config with small test values."""
    values: dict[str, Any] = {
        "active_elements": 2,
        "max_episodes": 3,
        "max_steps_per_episode": 40,
        "model_save_path": "/tmp/model",
        "logdir": "/tmp/logs",
        "dreamer_configs": ["flowgames", "size25m"],
    }
    values.update(overrides)
    return dreamer_agent.build_dreamer_agent_config(**values)


@pytest.mark.parametrize("active_elements", [2, 3, 4])
def test_the_action_is_the_coordinates_of_the_active_elements(
    active_elements: int,
) -> None:
    """One continuous action of width 3 n on the multielementwing topic."""
    wrapper = _agent_config(active_elements=active_elements)[
        "env_wrapper_config"
    ]
    assert wrapper["action_descriptions"] == {
        Topics.ACTION: {"type": "continuous", "size": 3 * active_elements}
    }, "The agent commands x y t of every active element"


@pytest.mark.parametrize("active_elements", [2, 3, 4])
def test_the_observation_has_five_values_per_active_element(
    active_elements: int,
) -> None:
    """The agent observes only the filter bank's 5 n values."""
    wrapper = _agent_config(active_elements=active_elements)[
        "env_wrapper_config"
    ]
    assert wrapper["obs_shapes"] == {
        Topics.OBSERVATION: (5 * active_elements,)
    }, "The observation is the pose and forces of the active elements"
    assert (
        len(observation_names(active_elements)) == 5 * active_elements
    ), "Three pose and two force values per element"
    assert (
        wrapper["env_node_name"] == Nodes.ENV
    ), "The agent talks to the experiment's environment node"


@pytest.mark.parametrize("active_elements", [1, 5])
def test_an_unsupported_element_count_is_rejected(
    active_elements: int,
) -> None:
    """The firmware runs with 2 to 4 active elements."""
    with pytest.raises(ValueError, match="active_elements"):
        _agent_config(active_elements=active_elements)


def test_training_length_and_checkpoints() -> None:
    """The run trains episodes x steps and saves at every episode end."""
    config = _agent_config(max_episodes=3, max_steps_per_episode=40)
    assert (
        config["total_timesteps"] == config["steps"] == 120
    ), "Dreamer must train for every step of every episode"
    assert (
        config["save_every"] == 0
    ), "Checkpoints come at episode ends, not on a wall-clock timer"


def test_dreamer_blocks_and_overrides_are_passed_through() -> None:
    """The chosen config blocks and dotted overrides reach the agent."""
    config = _agent_config(
        dreamer_overrides={"jax.platform": "cpu"}, model_load_path="/ckpt"
    )
    assert config["dreamer_configs"] == [
        "flowgames",
        "size25m",
    ], "The Dreamer blocks are the ones the run selects"
    assert config["dreamer_overrides"] == {
        "jax.platform": "cpu"
    }, "Overrides from the command line must reach Dreamer"
    assert config["model_load_path"] == "/ckpt", "A resume path is kept"


def test_the_config_passes_the_dreamer_launcher_checks() -> None:
    """The Dreamer launcher accepts the built config."""
    input_checks(_agent_config())


def test_the_agent_observes_the_observation_and_earns_lift_to_drag() -> None:
    """One agent, observing the observation topic, with a known reward."""
    agents = build_agents_config().agents
    assert set(agents) == {Agents.AGENT_0}, "The run has one agent"
    agent = agents[Agents.AGENT_0]
    assert agent.obs_spec == [
        {"topic": Topics.OBSERVATION, "include_age": False}
    ], "The agent must observe the configured pose and force vector"
    assert agent.reward_spec == [
        Topics.FEEDBACK
    ], "A complete step needs fresh raw forces as well as an observation"
    rewards = build_reward_fns(
        agent_id=Agents.AGENT_0,
        active_elements=2,
        control_hz=30.0,
        window_s=0.5,
        min_drag=0.01,
    )
    assert (
        agent.reward_fn in rewards
    ), "The agent's reward must be in the run's reward registry"


def test_hydra_selects_dreamer_with_the_drag_control_settings() -> None:
    """The shipped agent is Dreamer for 10 episodes with flowgames/size25m."""
    cfg = _compose(["+agent.dreamer_overrides.jax.platform=cpu"])
    assert cfg.agent.type == "dreamer", "The default agent is Dreamer"
    assert cfg.agent.max_episodes == 10, "Ten episodes, as in drag control"
    assert list(cfg.agent.dreamer_configs) == [
        "flowgames",
        "size25m",
    ], "The Dreamer blocks of drag control"
    assert (
        cfg.agent.dreamer_overrides.jax.platform == "cpu"
    ), "A CPU run is selected from the command line"


def test_process_configs_launch_dreamer_with_the_built_config() -> None:
    """The agent process gets the Dreamer launcher and the run's values."""
    cfg = _compose()
    section = OmegaConf.to_container(cfg.multielementwing, resolve=True)
    assert isinstance(section, dict), "The section must be a mapping"
    configs = build_process_configs(
        active_elements=int(cfg.active_elements),
        layout=build_propeller_layout(
            prop_ids=list(cfg.propellers.prop_ids),
            prop_speeds_rpm=list(cfg.propellers.prop_speeds_rpm),
        ),
        control_hz=float(cfg.control_hz),
        multielementwing=cast(dict[str, Any], section),
        agent_process={
            "type": "agent",
            "launch_fn_name": "launch_dreamer_agent",
            "config": dreamer_agent.build_dreamer_agent_config(
                active_elements=int(cfg.active_elements),
                max_episodes=int(cfg.agent.max_episodes),
                max_steps_per_episode=int(cfg.max_steps_per_episode),
                model_save_path="/tmp/model",
                logdir="/tmp/logs",
                dreamer_configs=list(cfg.agent.dreamer_configs),
            ),
        },
    )
    agent = configs[Agents.AGENT_0]
    assert (
        agent["launch_fn_name"] == "launch_dreamer_agent"
    ), "The agent process must start Dreamer"
    assert (
        agent["config"]["total_timesteps"] == 10 * 1800
    ), "Ten episodes of 1800 steps"
