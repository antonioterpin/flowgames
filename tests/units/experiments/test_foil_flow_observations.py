"""Optional camera flow reaches foil learners without changing force rewards."""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf

from experiments.foil_control.setup_v1.configs.agents import Agents
from experiments.foil_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.foil_control.setup_v1.launcher_fns import launcher_fns
from experiments.foil_control.setup_v1.run import FoilRun, build_run
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState
from flowgames.environment.types import INJECTED_KEYS_KEY
from flowgames.vision.utils import input_checks as vision_input_checks


def _run(*overrides: str) -> FoilRun:
    """Build a foil run from the shipped presets without launching devices."""
    with initialize_config_module(
        config_module="experiments.foil_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(config_name="config", overrides=list(overrides))
    return build_run(
        cast(dict[str, Any], OmegaConf.to_container(cfg, resolve=True)),
        output_dir="out",
    )


@pytest.mark.parametrize("agent", ["ppo", "dreamer", "dreamer_cpu"])
@pytest.mark.parametrize("shape", [(64, 64), (16, 24)])
def test_learners_receive_the_configured_flow_grid(
    agent: str, shape: tuple[int, int]
) -> None:
    """Producer, subscription and wrapper agree; force rewards stay fixed."""
    run = _run(
        f"agent={agent}",
        "agent.observations=[flow]",
        "objective=lift_max",
        f"+vision.flow_height={shape[0]}",
        f"+vision.flow_width={shape[1]}",
        "+vision.publish.flow=false",
    )
    agent_config = run.process_configs[Agents.AGENT_0]["config"]
    shapes = agent_config["env_wrapper_config"]["obs_shapes"]
    assert shapes == {
        Topics.FOIL_JOINT_ANGLES: (7,),
        Topics.LOADCELL_FORCES: (2,),
        Topics.VISION_FLOW: (*shape, 2),
    }, "Append the actual published flow shape to the existing observations"
    assert run.agents_config.agents[Agents.AGENT_0].obs_topics == list(
        shapes
    ), "Subscribe to every wrapper input"
    vision = dict(run.process_configs[Nodes.VISION]["config"])
    assert vision["publish"][
        "flow"
    ], "Observed flow must publish even if a local setting disables it"
    assert not vision["publish"][
        "image"
    ], "Flow observation does not require publishing images"
    assert (
        run.env_config["command_topics"][Nodes.VISION] == Topics.VISION_CMD
    ), "Camera participates in the episode lifecycle"
    assert (
        NETWORK_CONFIG.get_subscribers_for_node(Nodes.ENV)[Topics.VISION_FLOW]
        == "on_vision_flow"
    ), "Deliver the camera flow to the environment"
    injected = {
        "env_node_name": Nodes.ENV,
        "command_topic": Topics.VISION_CMD,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "run_start_time": 0.0,
        "name": Nodes.VISION,
    }
    vision.update(injected)
    vision[INJECTED_KEYS_KEY] = sorted(injected)
    vision_input_checks(vision, NETWORK_CONFIG)
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()},
        latest_measurements={
            Topics.LOADCELL_FORCES: np.array([10.0, 2.0]),
            Topics.VISION_FLOW: np.ones((*shape, 2)),
        },
    )
    assert (
        run.reward_fns["lift_max"](state) == 10.0
    ), "Flow is an observation, not a replacement reward"


@pytest.mark.parametrize(
    "agent", ["ppo", "dreamer", "dreamer_cpu", "beacon", "replay"]
)
def test_default_runs_keep_the_camera_off(
    agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Force-only runs do not even resolve the optional camera configuration."""
    load = Mock(side_effect=AssertionError("Unexpected camera configuration"))
    monkeypatch.setattr(
        "experiments.foil_control.setup_v1.run.load_vision_config", load
    )
    run = _run(f"agent={agent}")
    assert Nodes.VISION not in run.process_configs, "No unused camera process"
    assert (
        Nodes.VISION not in run.env_config["command_topics"]
    ), "Do not wait for an absent camera"
    assert (
        Topics.VISION_FLOW
        not in run.agents_config.agents[Agents.AGENT_0].obs_topics
    ), "Keep the original observation contract"


@pytest.mark.parametrize("selection", ["[forces]", "flow", "[flow,typo]"])
def test_unknown_observations_fail_before_startup(selection: str) -> None:
    """Reject misspelled topics and a scalar instead of the topic list."""
    with pytest.raises(ValueError, match=r"agent\.observations"):
        _run(f"agent.observations={selection}")


def test_estimator_selection_and_invalid_requests() -> None:
    """Reuse estimator presets and reject unsupported selections early."""
    run = _run("agent.observations=[flow]", "agent.estimator=admm_huber_dis")
    estimator = run.process_configs[Nodes.VISION]["config"][
        "ff_estimator_config"
    ]
    assert (
        estimator["estimator"] == "consensus"
    ), "Use the existing estimator presets"
    with pytest.raises(ValueError, match="Unknown flow estimator"):
        _run("agent.observations=[flow]", "agent.estimator=typo")
    with pytest.raises(ValueError, match="PPO and Dreamer"):
        _run("agent=beacon", "+agent.observations=[flow]")


def test_optional_camera_launcher_delegates_to_the_shared_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optional process runs the same camera launcher as pinball."""
    launch = Mock()
    monkeypatch.setattr("flowgames.vision.launch_camera", launch)
    launcher_fns["launch_camera"](
        config={}, agents_config=None, network_config=None
    )
    launch.assert_called_once_with(
        config={}, agents_config=None, network_config=None
    )
