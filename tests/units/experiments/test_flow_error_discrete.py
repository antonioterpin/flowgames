"""Error-only observations, categorical motor commands and native QR-DQN."""

from itertools import product
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
from hydra import compose, initialize_config_module
import numpy as np
import pytest

from experiments.drag_control.setup_v1.flow_tracking import FlowTrackingTask
from flowgames.environment.wrappers.base_wrapper import FlowGamesWrapperBase, FlowGamesRunDoneError
from flowgames.vision.normalization import normalize_flow


def packet(field, elapsed=10):
    return np.concatenate([[[elapsed, 42]], field.reshape(256, 2)])


def test_independent_normalization_retains_amplitude_error_and_reward():
    task = FlowTrackingTask((-2, 0), bottom_target=-2, phase_durations_seconds=(5, 20, 5))
    target = task.target_field(10)
    measured = 3 * target + 4
    before = measured.copy()
    observation = task.normalized_error_observation(packet(measured))
    assert observation.shape == (257, 2)
    np.testing.assert_array_equal(observation[0], [0, -4])
    np.testing.assert_allclose(observation[1:], 0, atol=1e-7)
    assert task.diagnostics(packet(measured))["reward"] < 0
    np.testing.assert_array_equal(measured, before)
    exact = task.normalized_error_observation(packet(target))
    np.testing.assert_array_equal(exact, 0)
    # Temporal metadata never enters the policy array.
    assert exact.size == 514


def test_constant_and_invalid_fields():
    normalized, bounds = normalize_flow(np.full((16,16,2), 7, np.float32))
    np.testing.assert_array_equal(normalized, 0)
    np.testing.assert_array_equal(bounds, [7,7])
    with pytest.raises(ValueError):
        normalize_flow(np.array([np.nan]))


def test_vision_normalization_publishes_bounds_without_changing_raw_flow():
    from flowgames.vision.publisher import ImagePublisher
    published = {}
    fake = SimpleNamespace(pub_flow=True, flow_height=16, flow_width=16,
        config={"normalize_flow": True, "flow_range_topic": "range"},
        publish=lambda *,topic,message:published.update({topic:message}))
    raw = np.linspace(-4,8,512,dtype=np.float32).reshape(16,16,2)
    original = raw.copy()
    ImagePublisher.publish_flow(fake,topic="flow",flow=raw)
    np.testing.assert_array_equal(published["range"],[-4,8])
    assert published["flow"].min() == -1 and published["flow"].max() == 1
    np.testing.assert_array_equal(raw,original)
    fake.config["normalize_flow"] = False
    ImagePublisher.publish_flow(fake,topic="flow",flow=raw)
    np.testing.assert_array_equal(published["flow"],raw)


def test_joint_action_enumerates_all_and_only_ternary_motor_commands():
    space, encode = FlowGamesWrapperBase._define_action_space_and_encoder(None,
        dict(type="discrete", size=3, n_actions=1, joint=True, topic="motors.commanded_speed"), gym.spaces)
    assert isinstance(space, gym.spaces.Discrete) and space.n == 27
    commands = {tuple(encode(i)["motors.commanded_speed"]) for i in range(27)}
    assert commands == set(product((-1.,0.,1.), repeat=3))
    np.testing.assert_array_equal(encode(13)["motors.commanded_speed"], [0,0,0])
    for invalid in [-1,27,1.5]:
        with pytest.raises(ValueError):
            encode(invalid)


@pytest.mark.parametrize("preset", ["pinball_flow_error_discrete", "pinball_flow_error_dreamer"])
def test_entrypoint_error_only_preserves_reward_cadence_and_propellers(monkeypatch, tmp_path, preset):
    from experiments.drag_control.setup_v1 import run
    with initialize_config_module(config_module="experiments.drag_control.setup_v1.configs", version_base=None):
        cfg = compose(config_name="config", overrides=[f"+experiment={preset}"])
    captured = {}
    monkeypatch.setattr(run.HydraConfig,"get",lambda:SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path))))
    monkeypatch.setattr(run.gg,"attach",lambda *a,**kw:None)
    monkeypatch.setattr(run,"maybe_start_channel",lambda *a,**kw:None)
    monkeypatch.setattr(run,"run_flowgames_experiment",lambda **kw:captured.update(kw))
    run.main.__wrapped__(cfg)
    agent = captured["agents_config"].agents["agent0"]
    assert agent.phase_clock_hz is None
    assert set(agent.obs_spec) == {"vision.flow_reference", "agent.previous_action"}
    wrapper = captured["process_configs"]["agent0"]["config"]["env_wrapper_config"]
    assert wrapper["observation_keys"] == ["vision.flow_reference"]
    if cfg.agent.type == "dreamer":
        assert wrapper["flatten_observation_keys"] == ["vision.flow_reference"]
        assert list(cfg.agent.dreamer_configs) == ["flowgames", "size1m"]
    task = captured["reward_fns"]["flow_tracking"]
    raw = packet(task.target_field(10))
    obs = agent.obs_filters["vision.flow_reference"](raw)
    # Exercise the policy boundary: internal pacing feedback is discarded.
    fake = SimpleNamespace(_obs_shapes={"vision.flow_reference": (257,2)},
                           _observation_keys=wrapper["observation_keys"])
    result = FlowGamesWrapperBase._process_observation(fake, {
        "vision.flow_reference": obs, "agent.previous_action": np.ones(3),
        "motors.speed": np.ones(5), "phase_clock": np.ones(2)})
    assert set(result) == {"vision.flow_reference"}
    assert result["vision.flow_reference"].size == 514
    assert task(SimpleNamespace(latest_measurements={"vision.flow_reference":raw})) == 0
    assert captured["process_configs"]["filter_bank"]["config"]["sampling_hz"] == 10
    assert captured["process_configs"]["vision"]["config"]["normalize_flow"] is True
    assert "torque" not in captured["process_configs"]
    commands=[cmd for stage in captured['env_config']['reset_spec'] for _,cmd in stage]
    assert commands[0].data['values']==[0,0,0,-1,1]
    assert commands[1].data['duration']==10
    from flowgames.environment.utils import config_validation
    config_validation(captured['env_config'],captured['agents_config'],captured['network_config'],
                      captured['process_configs'],captured['launcher_fns'],captured['reward_fns'])


@pytest.mark.rl
def test_qrdqn_replays_across_physical_episode_boundaries(monkeypatch, tmp_path):
    pytest.importorskip("sb3_contrib")
    from experiments.shared.agents.qrdqn import launch
    from sb3_contrib import QRDQN
    from flowgames.environment.types import INJECTED_KEYS_KEY
    class Finite(gym.Env):
        observation_space = gym.spaces.Dict({"error": gym.spaces.Box(-10,10,(257,2),np.float32)})
        action_space = gym.spaces.Dict({"motor": gym.spaces.Discrete(27)})
        def __init__(self):
            self.episode = 0
            self.actions = []
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if self.episode == 3:
                raise FlowGamesRunDoneError("done")
            self.steps = 0
            return {"error": np.zeros((257,2),np.float32)}, {}
        def step(self, action):
            self.actions.append(action["motor"])
            self.steps += 1
            done = self.steps == 8
            if done: self.episode += 1
            return {"error": np.full((257,2),self.steps,np.float32)}, -1., done, False, {}
    env = Finite()
    monkeypatch.setattr(launch, "make_env", lambda *a:env)
    monkeypatch.setattr(launch.signal, "signal", lambda *a:None)
    config = dict(
        env_wrapper_config={"action_descriptions":{"motor":{}}},
        total_timesteps=24, model_save_path=str(tmp_path/"model"), logdir=str(tmp_path/"logs"),
        learning_starts=0, batch_size=4, gradient_steps=2, buffer_size=100,
        train_freq=(1,"episode"), device="cpu", seed=0, n_steps=3,
        policy_kwargs={"net_arch":[16],"n_quantiles":8})
    config.update(env_node_name="environment", initial_episode_number=0)
    config[INJECTED_KEYS_KEY] = ["env_node_name", "initial_episode_number"]
    launch.launch_qrdqn_agent(config, None, None)
    loaded = QRDQN.load(tmp_path/"model_latest", device="cpu")
    loaded.load_replay_buffer(tmp_path/"model_replay_buffer.pkl")
    assert loaded.replay_buffer.size() == 24
    assert loaded._n_updates == 6
    assert loaded.observation_space.shape == (514,)
    assert loaded.action_space.n == 27
    assert len(env.actions) == 24
    assert all(0 <= x < 27 for x in env.actions)
    assert len((tmp_path/"logs/scores.jsonl").read_text().splitlines()) == 3
