"""Lossless flow vectors at the Dreamer boundary and Hydra wiring."""

from types import SimpleNamespace

import gym
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import pytest
from dreamerv3 import rssm
from hydra import compose, initialize_config_module

from experiments.drag_control.setup_v1 import run
from experiments.shared.agents.dreamer import runner
from experiments.shared.agents.dreamer.key_adapter import DreamerKeyAdapter


class FlowEnv(gym.Env):
    """A signed velocity field and scalar targets, without hardware."""

    def __init__(self):
        """Keep native grid observations available for immutability checks."""
        self.flow = np.linspace(-3, 4, 512, dtype=np.float32).reshape(16, 16, 2)
        self.target = np.array([0, -2], dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            'vision.flow': gym.spaces.Box(-np.inf, np.inf, (16, 16, 2), np.float32),
            'vision.flow_reference': gym.spaces.Box(-np.inf, np.inf, (2,), np.float32),
        })
        self.action_space = gym.spaces.Dict({
            'motors.commanded_speed': gym.spaces.Box(-1, 1, (3,), np.float32),
        })

    def reset(self, **kwargs):
        """Return the same physical arrays to detect unintended mutation."""
        return {'vision.flow': self.flow, 'vision.flow_reference': self.target}, {}

    def step(self, action):
        """Use the legacy four-value step API of the real FlowGames wrapper."""
        return self.reset()[0], -0.5, False, {}


def test_dreamer_error_only_vector_and_joint_categorical_action(monkeypatch):
    """Exercise the real Dreamer wrappers for every one of the 27 choices."""
    class ErrorEnv(gym.Env):
        observation_space = gym.spaces.Dict({
            'vision.flow_reference': gym.spaces.Box(-np.inf,np.inf,(257,2),np.float32)})
        action_space = gym.spaces.Dict({'motors.commanded_speed': gym.spaces.Discrete(27)})
        def reset(self, **kwargs):
            return {'vision.flow_reference':np.arange(514,dtype=np.float32).reshape(257,2)}, {}
        def step(self, action):
            self.last_action = action['motors.commanded_speed']
            assert self.action_space.contains(action)
            return self.reset()[0], -.5, False, {}
    raw=ErrorEnv()
    monkeypatch.setattr(runner,'make_flowgames_env',lambda *_:raw)
    cfg=runner.build_config({'dreamer_configs':['flowgames','size1m'],'logdir':'/tmp/error-vector-test'})
    env=runner.make_env(cfg,{'flatten_observation_keys':['vision.flow_reference']},None,None,0)
    assert env.obs_space['vision_flow_reference'].shape == (514,)
    assert set(env.obs_space)=={'vision_flow_reference','reward','is_first','is_last','is_terminal'}
    act=env.act_space['motors_commanded_speed']
    assert act.discrete and act.high == 27 and act.shape == ()
    assert cfg.agent.dyn.rssm.deter == 512
    env.step({'motors_commanded_speed':np.int32(0),'reset':True})
    for i in range(27):
        obs=env.step({'motors_commanded_speed':np.int32(i),'reset':False})
        assert raw.last_action==i
        np.testing.assert_array_equal(obs['vision_flow_reference'],np.arange(514))
    env.close()


@pytest.mark.parametrize('flatten', [False, True])
def test_runner_preserves_signed_values_and_native_grid(monkeypatch, flatten):
    """Both reset and step expose the advertised shape without rescaling."""
    raw = FlowEnv()
    original = raw.flow.copy()
    passed_configs = []

    def make_raw(config, *_args):
        passed_configs.append(config)
        return raw

    monkeypatch.setattr(runner, 'make_flowgames_env', make_raw)
    cfg = runner.build_config({
        'dreamer_configs': ['flowgames', 'size25m'], 'logdir': '/tmp/vector-test',
    })
    wrapper_cfg = {'flatten_observation_keys': ['vision.flow']} if flatten else {}
    env = runner.make_env(cfg, wrapper_cfg, None, None, 0)
    expected = (512,) if flatten else (16, 16, 2)
    assert env.obs_space['vision_flow'].shape == expected
    assert env.obs_space['vision_flow_reference'].shape == (2,)
    action = {'motors_commanded_speed': np.zeros(3, np.float32), 'reset': True}
    for reset in (True, False):
        action['reset'] = reset
        obs = env.step(action)
        np.testing.assert_array_equal(obs['vision_flow'], original.reshape(expected))
        np.testing.assert_array_equal(obs['vision_flow_reference'], raw.target)
        assert obs['vision_flow'].dtype == np.float32
    np.testing.assert_array_equal(raw.flow, original)
    assert raw.observation_space['vision.flow'].shape == (16, 16, 2)
    assert 'flatten_observation_keys' not in passed_configs[0]
    assert bool(wrapper_cfg) is flatten  # Runner must not consume caller config.
    env.close()


@pytest.mark.parametrize('keys', [('missing',), 'vision.flow'])
def test_adapter_rejects_bad_flatten_keys(keys):
    """Reject typos and an accidental string instead of a sequence."""
    with pytest.raises((TypeError, ValueError), match='flatten|sequence'):
        DreamerKeyAdapter(FlowEnv(), flatten_observation_keys=keys)


def test_vector_reaches_real_dreamer_mlp_encoder_and_decoder(monkeypatch):
    """Exercise the signed vector reconstruction path on CPU-sized modules."""
    raw = FlowEnv()
    monkeypatch.setattr(runner, 'make_flowgames_env', lambda *_args: raw)
    cfg = runner.build_config({
        'dreamer_configs': ['flowgames', 'size25m'], 'logdir': '/tmp/vector-test',
    })
    env = runner.make_env(cfg, {'flatten_observation_keys': ['vision.flow']}, None, None, 0)
    spaces = {k: v for k, v in env.obs_space.items() if k.startswith('vision_')}
    enc = rssm.Encoder(spaces, units=8, layers=1, name='enc')
    dec = rssm.Decoder(spaces, units=8, layers=1, name='dec')
    assert not enc.imgkeys and not dec.imgkeys
    assert 'vision_flow' in enc.veckeys and 'vision_flow' in dec.veckeys

    def forward():
        obs = {
            'vision_flow': jnp.asarray(raw.flow.reshape(1, 1, 512)),
            'vision_flow_reference': jnp.asarray(raw.target.reshape(1, 1, 2)),
        }
        reset = jnp.zeros((1, 1), bool)
        _, _, tokens = enc({}, obs, reset, training=False)
        feat = {'deter': tokens, 'stoch': jnp.ones((1, 1, 2, 2))}
        _, _, recon = dec({}, feat, reset, training=False)
        return tokens, recon['vision_flow'].pred(), recon['vision_flow'].loss(obs['vision_flow'])

    _, (tokens, pred, loss) = nj.pure(forward)({}, seed=0, create=True)
    assert tokens.shape == (1, 1, 8)
    assert pred.shape == (1, 1, 512)
    assert np.isfinite(loss).all()
    assert np.min(pred) < 0  # Reconstruction is not constrained by sigmoid.
    env.close()


@pytest.mark.parametrize('encoder', ['cnn', 'mlp'])
@pytest.mark.parametrize('case', ['tunings', 'regions', 'no_flow'])
def test_hydra_option_reaches_only_dreamer_boundary(monkeypatch, tmp_path, encoder, case):
    """Keep raw rewards, target observations, and native flow publication."""
    with initialize_config_module(config_module='experiments.drag_control.setup_v1.configs', version_base=None):
        cfg = compose(config_name='config', overrides=[
            '+experiment=pinball_flow_tracking', f'art_case={case}',
            f'agent.flow_encoder={encoder}', 'viewer=false',
        ])
    captured = {}
    monkeypatch.setattr(run.HydraConfig, 'get', lambda: SimpleNamespace(runtime=SimpleNamespace(output_dir=str(tmp_path))))
    monkeypatch.setattr(run.gg, 'attach', lambda *_a, **_kw: None)
    monkeypatch.setattr(run, 'maybe_start_channel', lambda *_a, **_kw: None)
    monkeypatch.setattr(run, 'run_flowgames_experiment', lambda **kw: captured.update(kw))
    run.main.__wrapped__(cfg)
    native = captured['process_configs']['agent0']['config']['env_wrapper_config']
    assert 'torque.filtered' not in native['obs_shapes']
    has_flow = case != 'no_flow'
    assert ('vision.flow' in native['obs_shapes']) is has_flow
    if has_flow:
        assert native['obs_shapes']['vision.flow'] == (16, 16, 2)
    assert native.get('flatten_observation_keys', []) == (
        ['vision.flow'] if has_flow and encoder == 'mlp' else []
    )
    agent = captured['agents_config'].agents['agent0']
    assert 'torque.filtered' not in agent.obs_spec
    assert 'vision.flow' not in agent.obs_filters
    assert agent.phase_clock_hz == pytest.approx(1 / 30)
    assert 'torque' not in captured['process_configs']
    packet = np.zeros((257, 2)); packet[0] = [15, 42]
    state = SimpleNamespace(latest_measurements={'vision.flow_reference': packet})
    assert captured['reward_fns']['flow_tracking'](state) == -.5
    np.testing.assert_array_equal(agent.obs_filters['vision.flow_reference'](packet), [0, -2])
    assert captured['process_configs']['vision']['config']['flow_height'] == 16
