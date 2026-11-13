"""Foil observation ablations leave rewards and actuator commands unchanged."""

from __future__ import annotations

from itertools import combinations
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
from experiments.foil_control.setup_v1.observations import (
    OBSERVATION_KEYS,
    FoilObservations,
    resolve_observations,
)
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
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=ppo",
                *(
                    []
                    if any(
                        value in {"agent=beacon", "agent=replay"}
                        for value in overrides
                    )
                    else [
                        "++agent.add_observations=[]",
                        "++agent.remove_observations=[]",
                        "++agent.zero_observations=[]",
                    ]
                ),
                *overrides,
            ],
        )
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
        "agent.add_observations=[flow]",
        "mode=lift_max",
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
def test_sensor_only_runs_keep_the_camera_off(
    agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Force-only runs do not even resolve the optional camera configuration."""
    load = Mock(side_effect=AssertionError("Unexpected camera configuration"))
    monkeypatch.setattr(
        "experiments.shared.observations.load_vision_config", load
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


@pytest.mark.parametrize(
    "selection", ["[typo]", "flow", "[flow,typo]", "[[flow]]"]
)
def test_unknown_observations_fail_before_startup(selection: str) -> None:
    """Reject misspelled topics and a scalar instead of the topic list."""
    with pytest.raises(ValueError, match=r"agent\.add_observations"):
        _run(f"agent.add_observations={selection}")


def test_estimator_selection_and_invalid_requests() -> None:
    """Reuse estimator presets and reject unsupported selections early."""
    run = _run(
        "agent.add_observations=[flow]", "agent.estimator=admm_huber_dis"
    )
    estimator = run.process_configs[Nodes.VISION]["config"][
        "ff_estimator_config"
    ]
    assert (
        estimator["estimator"] == "consensus"
    ), "Use the existing estimator presets"
    with pytest.raises(ValueError, match="Unknown flow estimator"):
        _run("agent.add_observations=[flow]", "agent.estimator=typo")
    with pytest.raises(ValueError, match="PPO and Dreamer"):
        _run("agent=beacon", "+agent.add_observations=[flow]")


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


_INPUTS = ("joint_angles", "forces", "flow", "episode_time", "previous_action")


@pytest.mark.parametrize("agent", ["ppo", "dreamer_cpu"])
@pytest.mark.parametrize(
    "selected",
    [subset for n in range(1, 6) for subset in combinations(_INPUTS, n)],
)
def test_observation_changes_compose_independently(
    agent: str, selected: tuple
) -> None:
    """Every nonempty input subset builds with the same force reward source."""
    add = [name for name in selected if name not in {"joint_angles", "forces"}]
    remove = [
        name for name in ("joint_angles", "forces") if name not in selected
    ]
    run = _run(
        f"agent={agent}",
        f"agent.add_observations=[{','.join(add)}]",
        f"agent.remove_observations=[{','.join(remove)}]",
    )
    wrapper = run.process_configs[Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]
    expected = {OBSERVATION_KEYS[name] for name in selected}
    assert (
        set(wrapper["obs_shapes"]) == expected
    ), "Only selected inputs reach the policy"
    config = run.agents_config.agents[Agents.AGENT_0]
    assert config.reward_spec == [
        Topics.LOADCELL_FORCES
    ], "Removing forces must retain reward measurements"
    assert (Nodes.VISION in run.process_configs) == (
        "flow" in selected
    ), "Only live flow needs a camera"
    sensors = {
        Topics.FOIL_JOINT_ANGLES: np.arange(7),
        Topics.LOADCELL_FORCES: np.array([10.0, 2.0]),
        Topics.VISION_FLOW: np.ones((64, 64, 2)),
    }
    actual = wrapper["observation_transform"](sensors, 0, {})
    assert (
        set(actual) == expected
    ), "Unselected sensors must not leak through the transform"
    assert {key: value.shape for key, value in actual.items()} == wrapper[
        "obs_shapes"
    ], "Derived inputs match advertised shapes"


@pytest.mark.parametrize(
    "profile",
    ["drag", "drag_time", "drag_action_feedback", "drag_time_action_feedback"],
)
@pytest.mark.parametrize("flow", ["absent", "live", "zero"])
@pytest.mark.parametrize("agent", ["ppo", "dreamer_cpu"])
def test_reduced_observations_with_optional_flow(
    profile: str, flow: str, agent: str
) -> None:
    """The four reduced sets compose with omitted, observed or zeroed flow."""
    added = ["drag"]
    removed = ["forces"]
    if "time" in profile:
        added.append("episode_time")
    if "action_feedback" in profile:
        added.append("previous_action")
    else:
        removed.append("joint_angles")
    if flow != "absent":
        added.append("flow")
    run = _run(
        f"agent={agent}",
        f"agent.add_observations={added}",
        f"agent.remove_observations={removed}",
        f"agent.zero_observations={'[flow]' if flow == 'zero' else '[]'}",
        "+vision.flow_height=16",
        "+vision.flow_width=32",
    )
    wrapper = run.process_configs[Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]
    sensors = {
        Topics.LOADCELL_FORCES: np.array([10.0, 2.0]),
        Topics.FOIL_JOINT_ANGLES: np.arange(7),
        Topics.VISION_FLOW: np.ones((16, 32, 2)),
    }
    actual = wrapper["observation_transform"](sensors, 0, {})
    expected = {"loadcell.drag"}
    if "time" in profile:
        expected.add("episode.time")
    if "action_feedback" in profile:
        expected.update({Topics.FOIL_JOINT_ANGLES, "agent.previous_action"})
    if flow != "absent":
        expected.add(Topics.VISION_FLOW)
        np.testing.assert_array_equal(
            actual[Topics.VISION_FLOW], np.full((16, 32, 2), flow == "live")
        )
    assert set(actual) == expected, "Expose only the explicitly selected inputs"
    np.testing.assert_array_equal(actual["loadcell.drag"], [2.0])
    assert (Nodes.VISION in run.process_configs) == (
        flow == "live"
    ), "Masked flow needs no camera"
    assert (
        Topics.VISION_FLOW
        in run.agents_config.agents[Agents.AGENT_0].obs_topics
    ) == (flow == "live"), "Do not wait for omitted or zeroed flow"
    assert (Nodes.VISION in run.env_config["command_topics"]) == (
        flow == "live"
    ), "Do not reset an absent camera"


def test_time_actions_force_components_and_masking() -> None:
    """Time is normalized; action is the command; masked sensors keep shape."""
    inputs = FoilObservations(
        tuple(OBSERVATION_KEYS), frozenset({"joint_angles"}), horizon=4
    )
    sensors = {
        Topics.LOADCELL_FORCES: np.array([10.0, 2.0]),
        Topics.FORCE_MEAN: np.array([12.0, 3.0, 8.0]),
        Topics.VISION_FLOW: np.ones((64, 64, 2)),
    }
    action = np.full(7, 0.3, dtype=np.float32)
    result = inputs(sensors, 2, {Topics.FOIL_TARGET_ANGLES: action})
    np.testing.assert_array_equal(result["episode.time"], [0.5])
    np.testing.assert_array_equal(result["loadcell.lift"], [10])
    np.testing.assert_array_equal(result["loadcell.drag"], [2])
    np.testing.assert_array_equal(result[Topics.FORCE_MEAN], [12, 3, 8])
    np.testing.assert_array_equal(result[Topics.FOIL_JOINT_ANGLES], np.zeros(7))
    action[:] = 0
    np.testing.assert_allclose(result["agent.previous_action"], 0.3)
    np.testing.assert_array_equal(inputs(sensors, 8, {})["episode.time"], [1])
    np.testing.assert_array_equal(
        inputs(sensors, 0, {})["agent.previous_action"], np.zeros(7)
    )
    assert inputs.sources == [
        Topics.LOADCELL_FORCES,
        Topics.FORCE_MEAN,
        Topics.VISION_FLOW,
    ], "Deduplicate force slices and omit masked feedback"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"observations": ["flow"]}, "Use agent.add_observations"),
        (
            {"add_observations": ["flow"], "remove_observations": ["flow"]},
            "add and remove",
        ),
        ({"remove_observations": ["joint_angles", "forces"]}, "at least one"),
        ({"zero_observations": ["flow"]}, "Only selected"),
        ({"remove_observations": "forces"}, "agent.remove_observations"),
        ({"zero_observations": ["typo"]}, "agent.zero_observations"),
    ],
)
def test_invalid_observation_modifications(changes: dict, message: str) -> None:
    """Ambiguous or ineffective requests fail before any devices start."""
    with pytest.raises(ValueError, match=message):
        resolve_observations({"type": "ppo", **changes}, 10)
    with pytest.raises(ValueError, match="must be positive"):
        resolve_observations({"type": "ppo"}, 0)


@pytest.mark.parametrize("mode", ["none", "image", "video"])
@pytest.mark.parametrize("zero_flow", [False, True])
def test_flow_observations_and_recording_are_independent(
    mode: str, zero_flow: bool
) -> None:
    """Flow masking only removes PIV; recording keeps its own lifecycle."""
    run = _run(
        "agent=dreamer",
        "agent.add_observations=[flow]",
        f"agent.zero_observations={'[flow]' if zero_flow else '[]'}",
        f"network_camera.mode={mode}",
        "+network_camera.camera_config.url=srt://recorder:8500",
    )
    for name, enabled, topic, launcher in (
        (Nodes.VISION, not zero_flow, Topics.VISION_CMD, "launch_camera"),
        (
            Nodes.NETWORK_CAMERA,
            mode != "none",
            Topics.NETWORK_CAMERA_CMD,
            "launch_recording",
        ),
    ):
        assert (
            name in run.process_configs
        ) == enabled, "Start each requested role independently"
        assert (
            name in run.network_config.nodes
        ) == enabled, "Network nodes follow active roles"
        assert (
            name in run.env_config["command_topics"]
        ) == enabled, "Only active roles receive lifecycle commands"
        if enabled:
            assert (
                run.process_configs[name]["launch_fn_name"] == launcher
            ), "Keep role-specific launchers"
            assert (
                run.env_config["command_topics"][name] == topic
            ), "Use separate command topics"
    if mode != "none":
        recording = run.process_configs[Nodes.NETWORK_CAMERA]["config"]
        assert (
            recording["camera_config"]["url"] == "srt://recorder:8500"
        ), "Keep recording overrides independent"
        assert (
            "ff_estimator_config" not in recording
        ), "The recorder has no flow estimator"
    if not zero_flow:
        vision = run.process_configs[Nodes.VISION]["config"]
        assert vision["publish"]["flow"], "Keep the policy's live flow input"
        assert "mode" not in vision, "PIV has no episode recording mode"


def test_piv_video_records_into_the_run_folder() -> None:
    """An enabled PIV video writes to the run's videos/vision folder."""
    run = _run(
        "agent=dreamer",
        "agent.add_observations=[flow]",
        "vision.video.enabled=true",
        "++vision.video.decimation=4",
    )
    video = run.process_configs[Nodes.VISION]["config"]["video"]
    assert video == {
        "enabled": True,
        "decimation": 4,
        "scale": 0.5,
        "dir": "out/videos/vision",
    }, f"The video must record into the run folder, got {video}"


def test_piv_video_is_off_by_default() -> None:
    """Flow observation alone records no video."""
    run = _run("agent=dreamer", "agent.add_observations=[flow]")
    video = run.process_configs[Nodes.VISION]["config"]["video"]
    assert not video["enabled"], "The PIV video must be opt-in."
    assert "dir" not in video, "A disabled video needs no folder."


def _checked_vision(run: FoilRun) -> dict[str, Any]:
    """The run's vision config, validated as the launcher will see it."""
    vision = dict(run.process_configs[Nodes.VISION]["config"])
    injected = {
        "env_node_name": Nodes.ENV,
        "command_topic": Topics.VISION_CMD,
        "info_topic": Topics.INFO,
        "first_episode_number": 0,
        "run_start_time": 0.0,
        "name": Nodes.VISION,
    }
    checked = {**vision, **injected, INJECTED_KEYS_KEY: sorted(injected)}
    vision_input_checks(checked, NETWORK_CONFIG)
    return vision


@pytest.mark.parametrize("agent", ["static", "replay", "beacon"])
def test_piv_video_starts_the_camera_without_flow(agent: str) -> None:
    """Video alone runs the camera: no flow computed, observations as set."""
    run = _run(f"agent={agent}", "vision.video.enabled=true")
    vision = _checked_vision(run)
    assert (
        vision["video"]["dir"] == "out/videos/vision"
    ), "The video must record into the run folder."
    assert not any(
        vision["publish"].values()
    ), f"A video-only camera publishes nothing, got {vision['publish']}"
    assert (
        run.env_config["command_topics"][Nodes.VISION] == Topics.VISION_CMD
    ), "The camera must get episode commands to cut the clips."
    assert (
        Topics.VISION_FLOW
        not in run.agents_config.agents[Agents.AGENT_0].obs_topics
    ), "The video must not change what the agent observes."


def test_piv_video_runs_the_camera_for_zeroed_flow() -> None:
    """Zeroed flow keeps the camera for the video but computes no flow."""
    run = _run(
        "agent=dreamer",
        "agent.add_observations=[flow]",
        "agent.zero_observations=[flow]",
        "vision.video.enabled=true",
    )
    vision = _checked_vision(run)
    assert not vision["publish"][
        "flow"
    ], "Zeroed flow must not be estimated for the video."
    assert vision["video"]["enabled"], "The video must still be recorded."


@pytest.mark.parametrize(
    ("forces", "ratio"),
    [([10.0, 2.0], 5.0), ([3.0, 0.2], 3.0), ([3.0, -1.0], 3.0)],
)
def test_lift_to_drag_follows_the_force_reading(
    forces: list[float], ratio: float
) -> None:
    """L/D comes from the same reading as lift and drag, drag floored."""
    inputs = FoilObservations(("joint_angles", "forces", "lift_to_drag"))
    sensors = {
        Topics.FOIL_JOINT_ANGLES: np.arange(7),
        Topics.LOADCELL_FORCES: np.array(forces),
    }
    result = inputs(sensors, 0, {})
    np.testing.assert_allclose(result["loadcell.lift_to_drag"], [ratio])
    assert (
        result["loadcell.lift_to_drag"].shape
        == inputs.shapes["loadcell.lift_to_drag"]
    ), "The derived ratio must match its advertised shape."
    assert inputs.sources == [
        Topics.FOIL_JOINT_ANGLES,
        Topics.LOADCELL_FORCES,
    ], "L/D needs no sensor beyond the load cell's forces."


@pytest.mark.parametrize(
    "objective",
    [
        ["objective=lift_to_drag"],
        [
            "objective=mean_lift_to_drag",
            "agent.remove_observations=[force_mean,episode_time]",
        ],
    ],
)
def test_lift_to_drag_extends_joint_feedback_and_forces(
    objective: list[str],
) -> None:
    """The policy sees [joint feedback, lift, drag, lift/drag]."""
    run = _run(
        "agent=dreamer", "agent.add_observations=[lift_to_drag]", *objective
    )
    wrapper = run.process_configs[Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]
    assert list(wrapper["obs_shapes"].items()) == [
        (Topics.FOIL_JOINT_ANGLES, (7,)),
        (Topics.LOADCELL_FORCES, (2,)),
        ("loadcell.lift_to_drag", (1,)),
    ], f"L/D must follow the default inputs, got {wrapper['obs_shapes']}"
