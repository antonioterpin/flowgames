"""Pinball flow tracking on the drag_control v1 defaults."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import gym
import numpy as np
import pytest
from gym import spaces
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v1 import run
from experiments.drag_control.setup_v1.flow_tracking import (
    OBSERVATION_PARTS,
    FlowTrackingTask,
)
from experiments.shared.agents.dreamer import runner
from experiments.shared.agents.dreamer.key_adapter import DreamerKeyAdapter
from experiments.shared.viewer import maybe_add_viewer
from flowgames.environment.state import FlowGamesEnvironmentState
from flowgames.environment.utils import config_validation


def packet(field, elapsed=10):
    """Pack a native field with a known episode timestamp."""
    return np.concatenate([[[elapsed, 42]], field.reshape(256, 2)])


@pytest.mark.parametrize(
    ("elapsed", "index"),
    [(0, 0), (29.999, 0), (30, 1), (59.9, 1)],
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
    task = FlowTrackingTask()
    flow = np.zeros((16, 16, 2), np.float32)
    obs = task.observation(packet(flow, elapsed=30))
    assert obs.ndim == 2, "A 2-D packet is logged as statistics, not values."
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
    size = sum(int(np.prod(shape)) for shape in OBSERVATION_PARTS.values())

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
        {
            "split_observation_keys": {
                "vision.flow_reference": OBSERVATION_PARTS
            }
        },
        MagicMock(),
        MagicMock(),
        0,
    )
    shapes = {key: env.obs_space[key].shape for key in OBSERVATION_PARTS}
    assert shapes == OBSERVATION_PARTS, "Each part keeps its own shape."
    assert (
        "vision_flow_reference" not in env.obs_space
    ), "The packed vector must not reach Dreamer."
    obs = env.step(
        {"motors_commanded_speed": np.zeros(3, np.float32), "reset": True}
    )
    np.testing.assert_array_equal(obs["flow"].ravel(), np.arange(512, 1024))
    env.close()


def test_split_must_match_observation_size():
    """A mismatched split is rejected before training."""
    raw = gym.Env()
    raw.observation_space = spaces.Dict({"x": spaces.Box(0, 1, (3,))})
    raw.action_space = spaces.Dict({"a": spaces.Box(0, 1, (1,))})
    with pytest.raises(ValueError, match="expected 3"):
        DreamerKeyAdapter(raw, split_observation_keys={"x": {"y": (2,)}})


@pytest.mark.parametrize("viewer", [False, True])
def test_entrypoint_uses_drag_control_defaults_without_torque(
    monkeypatch, tmp_path, viewer
):
    """Compose the preset up to the hardware launcher boundary."""
    with initialize_config_module(
        config_module="experiments.drag_control.setup_v1.configs",
        version_base=None,
    ):
        cfg = compose(
            config_name="config",
            overrides=[
                "+experiment=pinball_flow_tracking_dreamer",
                "art_checkpoint=checkpoint-for-test",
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
    monkeypatch.setattr(run, "maybe_start_channel", lambda *a, **kw: None)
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
    assert "torque" not in processes, "The torque node is not launched."
    assert (
        "torque" not in environment["command_topics"]
    ), "Nothing commands the torque node."
    assert (
        processes["filter_bank"]["config"]["sampling_hz"] == 30
    ), "Steps run at the drag_control 30 Hz."
    assert (
        environment["max_steps_per_episode"] == 1800
    ), "Episodes last 60 s at 30 Hz."
    commands = [cmd for stage in environment["reset_spec"] for _, cmd in stage]
    assert [cmd.command for cmd in commands] == [
        "set_actuators",
        "set_actuators",
        "sleep",
    ], "Use the drag_control reset without the torque reference."
    assert commands[-1].data["duration"] == 60, "Keep the 60 s settle."
    assert processes["motors"]["config"]["motor_ids"] == [
        3,
        4,
        5,
        8,
        20,
    ], "Cylinders 3-5 come before the propellers."
    agent_config = processes["agent0"]["config"]
    assert agent_config["dreamer_configs"] == [
        "flowgames",
        "size25m",
    ], "Use the drag_control Dreamer size."
    wrapper = agent_config["env_wrapper_config"]
    assert wrapper["action_descriptions"]["motors.commanded_speed"] == {
        "type": "continuous",
        "size": 3,
    }, "Actions stay continuous per cylinder."
    assert wrapper["obs_shapes"]["motors.speed"] == (
        3,
    ), "Only cylinder speeds are observed."
    agent = captured["agents_config"].agents["agent0"]
    assert agent.obs_spec == [
        "vision.flow_reference",
        "motors.speed",
        "agent.previous_action",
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
