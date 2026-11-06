"""Wing observation ablations preserve force objectives and full control."""

from itertools import combinations
from unittest.mock import Mock

import numpy as np
import pytest
from hydra import compose, initialize_config_module

from experiments.multielementwing_control.setup_v1.configs.agents import Agents
from experiments.multielementwing_control.setup_v1.configs.network import (
    NETWORK_CONFIG,
    Nodes,
    Topics,
)
from experiments.multielementwing_control.setup_v1.filters import (
    observation_filter_factory,
)
from experiments.multielementwing_control.setup_v1.launcher_fns import (
    launcher_fns,
)
from experiments.multielementwing_control.setup_v1.observations import (
    OBSERVATION_NAMES,
    resolve_observations,
)
from experiments.multielementwing_control.setup_v1.run import build_run
from flowgames.actuation.multielementwing.feedback import FEEDBACK_NAMES
from flowgames.environment.state import AgentState, FlowGamesEnvironmentState
from flowgames.environment.types import INJECTED_KEYS_KEY
from flowgames.vision.utils import input_checks as vision_input_checks


def _run(*overrides: str) -> dict:
    with initialize_config_module(
        config_module="experiments.multielementwing_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "agent=dreamer",
                "active_elements=2",
                *(
                    []
                    if any(
                        value in {"agent=beacon", "agent=replay"}
                        for value in overrides
                    )
                    else [
                        "++agent.observation_elements=null",
                        "++agent.sum_observed_forces=false",
                        "++agent.add_observations=[]",
                        "++agent.remove_observations=[]",
                        "++agent.zero_observations=[]",
                    ]
                ),
                *overrides,
            ],
        )
    return build_run(cfg, "out")


def _sensors(count: int = 4) -> dict:
    return {
        Topics.OBSERVATION: np.concatenate(
            [
                np.arange(3 * count) / 12,
                np.array([[10.0, 2.0], [20.0, 3.0], [30.0, 4.0], [40.0, 5.0]])[
                    :count
                ].ravel(),
            ]
        ),
        Topics.VISION_FLOW: np.full((16, 32, 2), 7.0, dtype=np.float32),
    }


@pytest.mark.parametrize("count", [2, 3, 4])
def test_default_observations_preserve_existing_policy_inputs(
    count: int,
) -> None:
    """Default policies retain their topic, width, channel order and values."""
    inputs = resolve_observations({"type": "dreamer"}, 10, count)
    sensors = _sensors(count)
    result = inputs(sensors, 0, {})
    assert inputs.shapes == {
        Topics.OBSERVATION: (5 * count,)
    }, "Keep checkpoint input shapes"
    assert list(result) == [Topics.OBSERVATION], "Keep the original vector key"
    np.testing.assert_allclose(
        result[Topics.OBSERVATION], sensors[Topics.OBSERVATION]
    )


@pytest.mark.parametrize(
    "selected",
    [
        subset
        for n in range(1, 8)
        for subset in combinations(OBSERVATION_NAMES, n)
    ],
)
def test_every_nonempty_observation_subset_selects_only_requested_values(
    selected: tuple,
) -> None:
    """No removed input leaks into the policy, including force components."""
    agent = {
        "type": "dreamer",
        "add_observations": [
            name for name in selected if name not in {"pose", "forces"}
        ],
        "remove_observations": [
            name for name in ("pose", "forces") if name not in selected
        ],
    }
    inputs = resolve_observations(agent, 4, 4)
    sensors = _sensors()
    sensors[Topics.VISION_FLOW] = np.full(inputs.flow_shape, 7.0)
    action = np.arange(12, dtype=np.float32) / 20
    expected = {
        "pose": np.arange(12) / 12,
        "forces": [10, 2, 20, 3, 30, 4, 40, 5],
        "lift": [10, 20, 30, 40],
        "drag": [2, 3, 4, 5],
        "episode_time": [0.5],
        "previous_action": action.copy(),
    }
    result = inputs(sensors, 2, {Topics.ACTION: action})
    assert {
        key: value.shape for key, value in result.items()
    } == inputs.shapes, "Expose exactly the selected shape"
    if any(name != "flow" for name in selected):
        np.testing.assert_allclose(
            result[Topics.OBSERVATION],
            np.concatenate(
                [expected[name] for name in selected if name != "flow"]
            ),
        )
    if "flow" in selected:
        np.testing.assert_array_equal(result[Topics.VISION_FLOW], 7.0)
    assert (Topics.OBSERVATION in inputs.sources) == bool(
        set(selected) & {"pose", "forces", "lift", "drag"}
    ), "Derived-only inputs need no feedback subscription"


@pytest.mark.parametrize("agent", ["ppo", "dreamer_cpu"])
@pytest.mark.parametrize(
    "profile",
    [
        "drag",
        "drag_time",
        "drag_action_feedback",
        "drag_time_action_feedback",
        "flow",
    ],
)
@pytest.mark.parametrize("flow", ["absent", "live", "zero"])
def test_reduced_inputs_with_live_absent_and_zero_flow(
    agent: str, profile: str, flow: str
) -> None:
    """Selected inputs retain their meaning with live or masked flow."""
    added = [] if profile == "flow" else ["drag"]
    removed = [] if profile == "flow" else ["forces"]
    if "time" in profile:
        added.append("episode_time")
    if "action_feedback" in profile:
        added.append("previous_action")
    elif profile != "flow":
        removed.append("pose")
    if flow != "absent" or profile == "flow":
        added.append("flow")
    overrides = [
        f"agent={agent}",
        f"agent.add_observations={added}",
        f"agent.remove_observations={removed}",
        "active_elements=4",
        "reward.elements=[2]",
        "mode=lift_max",
        "+vision.flow_height=16",
        "+vision.flow_width=32",
    ]
    has_flow = flow != "absent" or profile == "flow"
    if flow == "zero":
        overrides.append("agent.zero_observations=[flow]")
    run = _run(*overrides)
    wrapper = run["process_configs"][Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]
    sensors = _sensors()
    if flow == "zero":
        del sensors[Topics.VISION_FLOW]
    actual = wrapper["observation_transform"](sensors, 0, {})
    expected: list[float] = [2, 3, 4, 5]
    if "action_feedback" in profile:
        expected = [*(np.arange(12) / 12), *expected]
    if "time" in profile:
        expected.append(0.0)
    if "action_feedback" in profile:
        expected.extend([0.0] * 12)
    if profile == "flow":
        expected = list(_sensors()[Topics.OBSERVATION])
    np.testing.assert_allclose(actual[Topics.OBSERVATION], expected)
    assert (
        Topics.VISION_FLOW in actual
    ) == has_flow, "Expose flow only when requested"
    if has_flow:
        np.testing.assert_array_equal(
            actual[Topics.VISION_FLOW],
            np.full((16, 32, 2), 0.0 if flow == "zero" else 7.0),
        )
    live = has_flow and flow != "zero"
    assert (
        Nodes.VISION in run["process_configs"]
    ) == live, "Only live flow needs a camera"
    assert (
        Nodes.VISION in run["env_config"]["command_topics"]
    ) == live, "Reset only a running camera"
    agent_config = run["agents_config"].agents[Agents.AGENT_0]
    assert (
        Topics.VISION_FLOW in agent_config.obs_topics
    ) == live, "Never wait for a masked camera"
    assert agent_config.reward_spec == [
        Topics.FEEDBACK
    ], "Keep raw measurements for reward"
    assert (
        wrapper["action_descriptions"][Topics.ACTION]["size"] == 12
    ), "All wings remain controlled"
    feedback = np.zeros(len(FEEDBACK_NAMES))
    feedback[12:20] = [10, 2, 20, 3, 30, 4, 40, 5]
    state = FlowGamesEnvironmentState(
        agents={Agents.AGENT_0: AgentState()},
        latest_measurements={Topics.FEEDBACK: feedback},
    )
    assert (
        run["reward_fns"]["lift_max"](state) == 20.0
    ), "Policy ablations do not change reward selection"


@pytest.mark.parametrize("elements", [None, [2], [3, 1]])
@pytest.mark.parametrize("summed", [False, True])
def test_observed_wings_and_aggregation_are_independent_of_reward(
    elements: list | None, summed: bool
) -> None:
    """Select and optionally sum observed forces while reward uses wing 4."""
    run = _run(
        "active_elements=4",
        "reward.elements=[4]",
        "agent.add_observations=[lift,drag]",
        "agent.remove_observations=[pose]",
        f"agent.observation_elements={elements if elements else 'null'}",
        f"agent.sum_observed_forces={str(summed).lower()}",
    )
    transform = run["process_configs"][Agents.AGENT_0]["config"][
        "env_wrapper_config"
    ]["observation_transform"]
    pairs = np.array([[10, 2], [20, 3], [30, 4], [40, 5]])[
        [wing - 1 for wing in (elements or [1, 2, 3, 4])]
    ]
    if summed:
        pairs = pairs.sum(axis=0, keepdims=True)
    np.testing.assert_array_equal(
        transform(_sensors(), 0, {})[Topics.OBSERVATION],
        np.concatenate([pairs.ravel(), pairs[:, 0], pairs[:, 1]]),
    )
    assert run["wandb_extras"]["reward_elements"] == [
        4
    ], "Observe and reward different wings"
    assert run["wandb_extras"]["observations"]["elements"] == (
        elements or [1, 2, 3, 4]
    ), "Record actual observed wing order"


def test_masks_time_and_action_need_no_sensor_values() -> None:
    """Masks keep dimensions; derived inputs reset and never alias actions."""
    inputs = resolve_observations(
        {
            "type": "ppo",
            "add_observations": ["flow", "episode_time", "previous_action"],
            "zero_observations": ["pose", "forces", "flow"],
        },
        4,
        2,
    )
    assert inputs.sources == [], "No masked sensor should be subscribed"
    action = np.full(6, 0.3, dtype=np.float32)
    result = inputs({}, 2, {Topics.ACTION: action})
    action[:] = 0
    np.testing.assert_allclose(
        result[Topics.OBSERVATION], [*([0.0] * 10), 0.5, *([0.3] * 6)]
    )
    np.testing.assert_array_equal(
        inputs({}, 0, {})[Topics.OBSERVATION], np.zeros(17)
    )
    assert (
        inputs({}, 8, {})[Topics.OBSERVATION][10] == 1.0
    ), "Episode time is capped at one"


def test_optional_camera_uses_the_configured_grid_and_estimator() -> None:
    """Camera shape, routing and lifecycle match foil's contract."""
    run = _run(
        "agent.add_observations=[flow]",
        "agent.estimator=admm_huber_dis",
        "+vision.flow_height=16",
        "+vision.flow_width=32",
        "+vision.publish.flow=false",
    )
    vision = dict(run["process_configs"][Nodes.VISION]["config"])
    assert vision["publish"]["flow"], "Publish the observed stream"
    assert not vision["publish"][
        "image"
    ], "Flow does not require published images"
    assert (
        vision["ff_estimator_config"]["estimator"] == "consensus"
    ), "Reuse estimator presets"
    assert (
        NETWORK_CONFIG.get_subscribers_for_node(Nodes.ENV)[Topics.VISION_FLOW]
        == "on_vision_flow"
    ), "Route the published grid"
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


@pytest.mark.parametrize(
    "agent", ["ppo", "dreamer", "dreamer_cpu", "replay", "beacon"]
)
def test_sensor_only_runs_do_not_resolve_a_camera(
    agent: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sensor-only and scripted runs require no vision configuration."""
    monkeypatch.setattr(
        "experiments.shared.observations.load_vision_config",
        Mock(side_effect=AssertionError("Unexpected camera")),
    )
    assert (
        Nodes.VISION not in _run(f"agent={agent}")["process_configs"]
    ), "Keep the camera optional"


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("agent.add_observations=[typo]", "agent.add_observations"),
        ("agent.remove_observations=[pose,forces]", "at least one"),
        ("agent.zero_observations=[flow]", "Only selected"),
        ("agent.observation_elements=[]", "agent.observation_elements"),
        ("agent.observation_elements=[1,1]", "agent.observation_elements"),
        ("agent.observation_elements=[3]", "agent.observation_elements"),
        ("agent.sum_observed_forces=1", "must be a boolean"),
    ],
)
def test_invalid_requests_fail_before_launch(
    override: str, message: str
) -> None:
    """Invalid masks and wing selections cannot silently alter a run."""
    with pytest.raises(ValueError, match=message):
        _run(override)


@pytest.mark.parametrize("agent", ["beacon", "replay"])
@pytest.mark.parametrize(
    "override",
    [
        "+agent.add_observations=[flow]",
        "+agent.observation_elements=[2]",
        "+agent.sum_observed_forces=true",
    ],
)
def test_scripted_agents_reject_policy_ablation_options(
    agent: str, override: str
) -> None:
    """A search must retain the measurements its evaluator needs."""
    with pytest.raises(ValueError, match="PPO and Dreamer"):
        _run(f"agent={agent}", override)


def test_ppo_preserves_training_resume_and_evaluation_options() -> None:
    """Foil PPO options reach the shared learner without changing controls."""
    run = _run(
        "agent=ppo",
        "agent.max_episodes=3",
        "max_steps_per_episode=12",
        "agent.train_epochs_per_episode=2",
        "agent.train_batch_size=4",
        "agent.load_model=checkpoint.zip",
        "agent.eval=true",
    )
    config = run["process_configs"][Agents.AGENT_0]["config"]
    assert (
        config["total_timesteps"],
        config["train_epochs_per_episode"],
        config["train_batch_size"],
    ) == (36, 2, 4), "Retain PPO training controls"
    assert (
        config["model_load_path"] == "checkpoint.zip"
    ), "Load the requested checkpoint"
    assert config["eval_only"], "Allow checkpoint evaluation"


@pytest.mark.parametrize(
    ("name", "target"),
    [
        ("launch_camera", "flowgames.vision.launch_camera"),
        ("launch_ppo_agent", "experiments.shared.agents.ppo.launch_ppo_agent"),
    ],
)
def test_optional_launchers_use_shared_implementations(
    name: str, target: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wing dispatch reaches the same camera and PPO processes as foil."""
    launch = Mock()
    monkeypatch.setattr(target, launch)
    launcher_fns[name](config={}, agents_config=None, network_config=None)
    launch.assert_called_once_with(
        config={}, agents_config=None, network_config=None
    )


def test_force_memory_still_protects_policy_inputs() -> None:
    """Selecting forces keeps finite held readings across an ADC failure."""
    filter_fn = observation_filter_factory(4)
    feedback = np.zeros(len(FEEDBACK_NAMES))
    feedback[12:20] = [10, 2, 20, 3, 30, 4, 40, 5]
    filter_fn(feedback)
    feedback[FEEDBACK_NAMES.index("adc_error")] = 1
    feedback[12:20] = np.nan
    inputs = resolve_observations(
        {
            "type": "dreamer",
            "remove_observations": ["pose"],
            "observation_elements": [1, 3],
            "sum_observed_forces": True,
        },
        10,
        4,
    )
    np.testing.assert_array_equal(
        inputs({Topics.OBSERVATION: filter_fn(feedback)}, 0, {})[
            Topics.OBSERVATION
        ],
        [40, 6],
    )
