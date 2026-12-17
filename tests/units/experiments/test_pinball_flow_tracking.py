"""Standalone pinball flow-tracking experiment."""

from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import gym
import numpy as np
import pytest
from gym import spaces
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from omegaconf.errors import MissingMandatoryValue

from experiments.flow_tracking import run
from experiments.flow_tracking.task import (
    DEFAULT_OBSERVATIONS,
    OBSERVATION_PARTS,
    FlowTrackingTask,
)
from experiments.shared.agents.dreamer import runner
from experiments.shared.agents.dreamer.key_adapter import DreamerKeyAdapter
from experiments.shared.viewer import maybe_add_viewer
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.environment.utils import config_validation
from flowgames.utils import POLLING_TIME_S


def packet(field, elapsed=10):
    """Pack a native field with a known episode timestamp."""
    return np.concatenate([[[elapsed, 42]], field.reshape(256, 2)])


@pytest.mark.parametrize(
    ("elapsed", "index"),
    [(0, 0), (29.999, 0), (30, 1), (59.9, 1), (90, 1)],
)
def test_targets_switch_after_thirty_seconds(elapsed, index):
    """The top stops in every second period while the bottom keeps moving."""
    task = FlowTrackingTask()
    field = task.target_field(elapsed)
    assert task.target_index(elapsed) == index, "Targets switch every 30 s."
    np.testing.assert_array_equal(field[:8, :, 0], -2)
    np.testing.assert_array_equal(field[8:, :, 0], task.targets[index])
    np.testing.assert_array_equal(field[..., 1], 0)


def test_observation_packs_scaled_fields_time_and_reward():
    """Both fields share the fixed scale; time and reward follow them."""
    task = FlowTrackingTask(
        observations=(*DEFAULT_OBSERVATIONS, "tracking_reward")
    )
    flow = np.zeros((16, 16, 2), np.float32)
    obs = task.observation(packet(flow, elapsed=30))
    assert obs.ndim == 1, "The packed observation is a flat vector."
    obs = obs.ravel()
    sizes = [int(np.prod(shape)) for shape in OBSERVATION_PARTS.values()]
    target, scaled, time, reward = np.split(obs, np.cumsum(sizes)[:-1])
    np.testing.assert_allclose(
        target, task._scale(task.target_field(30)).ravel()
    )
    np.testing.assert_allclose(scaled, 0.5)
    assert time == pytest.approx(0.5), "Time is normalized by 60 s."
    state = FlowGamesEnvironmentState(
        agents={},
        latest_measurements={"vision.flow_reference": packet(flow, 30)},
    )
    assert (
        reward == pytest.approx(task(state)) == pytest.approx(-0.5)
    ), "The observed reward must equal the training reward."


def test_invalid_packet_is_rejected():
    """A pre-episode field cannot supply rewards."""
    with pytest.raises(ValueError, match="timestamp"):
        FlowTrackingTask().diagnostics(packet(np.zeros((16, 16, 2)), -1))


def test_dreamer_splits_packet_into_images_and_vectors(monkeypatch):
    """Target and flow reach Dreamer's image encoder; the rest are vectors."""
    parts = FlowTrackingTask(
        observations=(*DEFAULT_OBSERVATIONS, "tracking_reward")
    ).observation_parts
    size = sum(int(np.prod(shape)) for shape in parts.values())

    class PacketEnv(gym.Env):
        observation_space = spaces.Dict(
            {
                "vision.flow_reference": spaces.Box(
                    -np.inf, np.inf, (size,), np.float32
                ),
                "agent.previous_action": spaces.Box(-1, 1, (3,), np.float32),
            }
        )
        action_space = spaces.Dict(
            {"motors.commanded_speed": spaces.Box(-1, 1, (3,), np.float32)}
        )

        def reset(self, **kwargs):
            return {
                "vision.flow_reference": np.arange(size, dtype=np.float32),
                "agent.previous_action": np.ones(3, np.float32),
            }, {}

        def step(self, action):
            return self.reset()[0], -0.5, False, False, {}

    monkeypatch.setattr(runner, "make_flowgames_env", lambda *_: PacketEnv())
    config = runner.build_config(
        {"dreamer_configs": ["flowgames", "size25m"], "logdir": "/tmp/pinball"}
    )
    env = runner.make_env(
        config,
        {"split_observation_keys": {"vision.flow_reference": parts}},
        MagicMock(),
        MagicMock(),
        0,
    )
    shapes = {key: env.obs_space[key].shape for key in parts}
    assert shapes == parts, "Each part keeps its own shape."
    assert (
        "vision_flow_reference" not in env.obs_space
    ), "The packed vector must not reach Dreamer."
    obs = env.step(
        {"motors_commanded_speed": np.zeros(3, np.float32), "reset": True}
    )
    np.testing.assert_array_equal(obs["flow"].ravel(), np.arange(512, 1024))
    obs = env.step(
        {"motors_commanded_speed": np.zeros(3, np.float32), "reset": False}
    )
    assert obs["reward"] == pytest.approx(
        -0.5
    ), "Learning still receives reward."
    env.close()


def test_split_must_match_observation_size():
    """A mismatched split is rejected before training."""
    raw = gym.Env()
    raw.observation_space = spaces.Dict({"x": spaces.Box(0, 1, (3,))})
    raw.action_space = spaces.Dict({"a": spaces.Box(0, 1, (1,))})
    with pytest.raises(ValueError, match="expected 3"):
        DreamerKeyAdapter(raw, split_observation_keys={"x": {"y": (2,)}})


@pytest.mark.parametrize("viewer", [False, True])
def test_entrypoint_runs_standalone_without_torque(
    monkeypatch, tmp_path, viewer
):
    """Compose the preset up to the hardware launcher boundary."""
    with initialize_config_module(
        config_module="experiments.flow_tracking.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "flow_estimator_checkpoint=checkpoint-for-test",
                "cylinders.cylinder_ids=[3,4,5]",
                "propellers.prop_ids=[8,20]",
                "agent.dreamer_configs=[flowgames,size25m]",
                "max_steps_per_episode=37",
                "reset_settle_s=2.5",
                "storage.image_period_s=0.4",
                "storage.flow_period_s=0.7",
                "storage.wandb_payloads=false",
                "flow_tracking.targets=[-2,0]",
                "flow_tracking.bottom_target=-2",
                "flow_tracking.switch_period_s=30",
                "flow_tracking.episode_seconds=60",
                "flow_tracking.flow_scale=4",
                "vision.flow_height=16",
                "vision.flow_width=16",
                f"viewer={str(viewer).lower()}",
            ],
        )
    captured = {}
    monkeypatch.setattr(
        run.HydraConfig,
        "get",
        lambda: SimpleNamespace(
            runtime=SimpleNamespace(output_dir=str(tmp_path))
        ),
    )
    monkeypatch.setattr(run, "attach_run_storage", lambda *a, **kw: None)
    monkeypatch.setattr(
        run, "run_flowgames_experiment", lambda **kw: captured.update(kw)
    )
    if viewer:
        monkeypatch.setattr(
            run,
            "maybe_add_viewer",
            lambda config, **kw: captured.update(viewer_config=config)
            or maybe_add_viewer(config, **kw),
        )
    run.main.__wrapped__(cfg)
    processes = captured["process_configs"]
    environment = captured["env_config"]
    vision = processes["vision"]["config"]
    assert vision["log_full_s"] == {
        "image": 0.4,
        "flow": 0.7,
    }, "Capture full PIV pairs and flows at the requested intervals."
    assert (
        vision["log_full_wandb"] is False
    ), "Full-resolution image pairs are persisted locally as raw arrays."
    assert (
        captured["experiment_name"] == "flow_tracking"
    ), "Tracking must have its own experiment and logging identity."
    assert "torque" not in processes, "The torque node is not launched."
    assert (
        "torque" not in environment["command_topics"]
    ), "Nothing commands the torque node."
    assert (
        environment["max_steps_per_episode"] == 37
    ), "Use the requested episode horizon."
    commands = [cmd for stage in environment["reset_spec"] for _, cmd in stage]
    assert [cmd.command for cmd in commands] == [
        "set_actuators",
        "set_actuators",
        "sleep",
    ], "Reset stops the cylinders and restores the propeller baseline."
    assert (
        commands[-1].data["duration"] == 2.5
    ), "Use the requested settling time."
    assert processes["motors"]["config"]["motor_ids"] == [
        3,
        4,
        5,
        8,
        20,
    ], "Cylinders 3-5 come before the propellers."
    assert processes["motors"]["config"]["feedback_motor_ids"] == [
        3,
        4,
        5,
    ], "Only cylinders should be polled for feedback."
    agent_config = processes["agent0"]["config"]
    assert agent_config["dreamer_configs"] == [
        "flowgames",
        "size25m",
    ], "Use the configured Dreamer size."
    wrapper = agent_config["env_wrapper_config"]
    assert (
        wrapper["obs_polling_freq"] == 1 / POLLING_TIME_S
    ), "Poll for readiness at the shared polling interval."
    assert wrapper["action_descriptions"]["motors.commanded_speed"] == {
        "type": "continuous",
        "size": 3,
    }, "Actions stay continuous per cylinder."
    assert wrapper["obs_shapes"] == {
        "vision.flow_reference": (1025,),
    }, "Only the tracking packet is observed by default."
    agent = captured["agents_config"].agents["agent0"]
    assert agent.obs_spec == [
        {"topic": "vision.flow_reference", "include_age": False},
    ], "The packet replaces the raw flow observation."
    np.testing.assert_array_equal(
        agent.obs_filters["motors.speed"]([1, 2, 3, 4, 5]), [1, 2, 3]
    )

    if viewer:
        viewer_config = captured["viewer_config"]
        assert "Torque" not in [
            panel["name"] for panel in viewer_config["panels"]
        ], "Without the torque node the viewer has no torque panel."
        assert [stream["topic"] for stream in viewer_config["streams"]] == [
            "vision.flow"
        ], "The viewer shows the live flow."
        assert {"Top flow", "Bottom flow", "Tracking reward"} <= {
            panel["name"] for panel in viewer_config["panels"]
        }, "The viewer plots the reference signal and the reward."
        signals = (
            captured["agents_config"]
            .agents["viewer"]
            .obs_filters["vision.flow_reference"](
                packet(np.zeros((16, 16, 2)), elapsed=40)
            )
        )
        np.testing.assert_allclose(
            signals,
            [0, 0, -2, 0, -0.5],
            err_msg="Split phase: the top target is 0, the bottom one -2.",
        )

    config_validation(
        environment,
        captured["agents_config"],
        captured["network_config"],
        processes,
        captured["launcher_fns"],
        captured["reward_fns"],
    )


def tracking_config(*overrides):
    """Resolve standalone settings without starting devices or logging."""
    with initialize_config_module(
        config_module="experiments.flow_tracking.configs", version_base=None
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "flow_estimator_checkpoint=checkpoint-for-test",
                "cylinders.cylinder_ids=[3,4,5]",
                "propellers.prop_ids=[8,20]",
                "agent.dreamer_configs=[flowgames,size25m]",
                "max_steps_per_episode=37",
                "reset_settle_s=2.5",
                "storage.image_period_s=0.4",
                "storage.flow_period_s=0.7",
                "storage.wandb_payloads=false",
                "flow_tracking.targets=[-2,0]",
                "flow_tracking.bottom_target=-2",
                "flow_tracking.switch_period_s=30",
                "flow_tracking.episode_seconds=60",
                "flow_tracking.flow_scale=4",
                "vision.flow_height=16",
                "vision.flow_width=16",
                *overrides,
            ],
        )
    return cast(
        dict[str, Any],
        OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True),
    )


def test_standalone_evaluation_loads_checkpoint_without_training(tmp_path):
    """Evaluation selects the shared eval-only runner and the supplied save."""
    config = tracking_config(
        "agent.eval=true",
        "agent.load_model=/training/logs/ckpt",
        "agent.max_episodes=10",
    )
    built = run.build_run(config, output_dir=str(tmp_path))
    agent = built["process_configs"]["agent0"]["config"]
    assert (
        agent["dreamer_overrides"]["script"] == "eval_only"
    ), "Evaluation must select the runner that makes no training updates."
    assert (
        agent["model_load_path"] == "/training/logs/ckpt"
    ), "The training checkpoint must reach Dreamer."
    assert (
        built["env_config"]["max_episodes"] == 10
    ), "Evaluation must use its requested episode limit."


def test_standalone_evaluation_requires_checkpoint(tmp_path):
    """An evaluation request cannot silently train a fresh policy."""
    with pytest.raises(ValueError, match=r"agent\.load_model"):
        run.build_run(
            tracking_config("agent.eval=true"), output_dir=str(tmp_path)
        )


def test_standalone_viewer_selection_controls_observation_topics(tmp_path):
    """A flow-only viewer does not subscribe to reward or motor traces."""
    built = run.build_run(
        tracking_config("viewer=true", "viewer_views=[flow]"),
        output_dir=str(tmp_path),
    )
    viewer = built["agents_config"].agents["viewer"]
    assert viewer.obs_spec == [
        {"topic": "vision.flow", "include_age": False}
    ], "Only selected views should add viewer observation requirements."


def test_standalone_checkpoint_option_is_required(monkeypatch):
    """The named estimator checkpoint is mandatory before launch."""
    with initialize_config_module(
        config_module="experiments.flow_tracking.configs", version_base=None
    ):
        cfg = compose(config_name="config")
    launch = MagicMock()
    monkeypatch.setattr(run, "run_flowgames_experiment", launch)
    with pytest.raises(
        MissingMandatoryValue, match="flow_estimator_checkpoint"
    ):
        run.main.__wrapped__(cfg)
    launch.assert_not_called()


def test_optional_observations_connect_policy_topics_and_action_relay(tmp_path):
    """Route optional observations to the policy and relay."""
    config = tracking_config(
        "agent.add_observations=[tracking_reward,motor_speeds,previous_action]"
    )
    built = run.build_run(config, output_dir=str(tmp_path))
    agent = built["agents_config"].agents["agent0"]
    wrapper = built["process_configs"]["agent0"]["config"]["env_wrapper_config"]
    assert set(wrapper["obs_shapes"]) == {
        "vision.flow_reference",
        "motors.speed",
        "agent.previous_action",
    }, "Dreamer receives the configured topics"
    assert (
        "tracking_reward"
        in wrapper["split_observation_keys"]["vision.flow_reference"]
    ), "Reward is present as a separate policy input"
    subscribers = built["network_config"].get_publishers_for_node("environment")
    assert {sub.actor for sub in subscribers["motors.commanded_speed"]} == {
        "motors",
        "filter_bank",
    }, "Both motors and the previous-action relay receive commands"
    raw = packet(np.zeros((16, 16, 2)), elapsed=30)
    assert agent.obs_filters["vision.flow_reference"](raw).shape == (
        wrapper["obs_shapes"]["vision.flow_reference"]
    ), "The filter produces the configured packet shape"


def test_removing_vision_from_policy_preserves_viewer_and_reward(tmp_path):
    """The viewer and reward keep receiving vision when the policy omits it."""
    config = tracking_config(
        "agent.add_observations=[motor_speeds]",
        "agent.remove_observations=[target_flow,flow,episode_time]",
        "viewer=true",
    )
    built = run.build_run(config, output_dir=str(tmp_path))
    wrapper = built["process_configs"]["agent0"]["config"]["env_wrapper_config"]
    assert set(wrapper["obs_shapes"]) == {
        "motors.speed"
    }, "Drop packed vision from policy"
    viewer = built["agents_config"].agents["viewer"]
    assert (
        "vision.flow_reference" in viewer.obs_filters
    ), "Keep viewer diagnostics"
    raw = packet(np.zeros((16, 16, 2)), elapsed=30)
    state = FlowGamesEnvironmentState(
        agents={}, latest_measurements={"vision.flow_reference": raw}
    )
    assert built["reward_fns"]["flow_tracking"](state) == pytest.approx(
        -0.5
    ), "Continue learning from the measured flow"


def test_selected_observations_can_be_masked(tmp_path):
    """Mask packed flow and motor feedback without changing reward."""
    config = tracking_config(
        "agent.add_observations=[motor_speeds]",
        "agent.zero_observations=[flow,motor_speeds]",
    )
    built = run.build_run(config, output_dir=str(tmp_path))
    agent = built["agents_config"].agents["agent0"]
    raw = packet(np.ones((16, 16, 2)), elapsed=30)
    observed = agent.obs_filters["vision.flow_reference"](raw)
    assert observed.shape == (1025,), "Masking preserves the packet shape"
    np.testing.assert_array_equal(observed[512:1024], 0)
    np.testing.assert_array_equal(
        agent.obs_filters["motors.speed"](np.ones(5)), np.zeros(3)
    )
    state = FlowGamesEnvironmentState(
        agents={}, latest_measurements={"vision.flow_reference": raw}
    )
    assert (
        built["reward_fns"][agent.reward_fn](state) < 0
    ), "Reward uses the physical field"


@pytest.mark.parametrize("enabled", [False, True])
def test_configured_flow_average(tmp_path, enabled):
    """Configure averaging for the shared observation and reward field."""
    overrides = (
        ("flow_tracking.include_flow_averaging=true",) if enabled else ()
    )
    built = run.build_run(tracking_config(*overrides), output_dir=str(tmp_path))
    vision = built["process_configs"]["vision"]["config"]
    assert vision["flow_filter_configs"] == (
        [{"type": "AverageFilter", "parameters": {"window_size": 3}}]
        if enabled
        else []
    ), "Averaging is opt-in and uses three fields"
    if enabled:
        agent = built["agents_config"].agents["agent0"]
        field = np.zeros((16, 16, 2), np.float32)
        field[..., 0] = 0.6
        raw = packet(field, elapsed=30)
        observed = agent.obs_filters["vision.flow_reference"](raw)
        np.testing.assert_allclose(
            observed[512:1024].reshape(field.shape), (field / 4 + 1) / 2
        )
        state = FlowGamesEnvironmentState(
            agents={}, latest_measurements={"vision.flow_reference": raw}
        )
        assert built["reward_fns"][agent.reward_fn](state) == pytest.approx(
            -0.8
        ), "Both consumers use the same published field"
