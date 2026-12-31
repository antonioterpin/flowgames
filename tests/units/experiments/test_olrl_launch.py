"""Check OLRL rewards, fixed-horizon rollouts and launcher lifecycle."""

from pathlib import Path
from unittest.mock import Mock

import gymnasium as gym
import numpy as np
import pytest

from flowgames.agents.types import AgentsConfig
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

pytest.importorskip("pontryagin", reason="Requires the olrl extra")

from experiments.shared.agents.olrl import launch as olrl


class _EpisodeEnv(gym.Env):
    """Two transitions with unequal rewards and topic-keyed actions."""

    observation_space = gym.spaces.Dict(
        {"torque": gym.spaces.Box(-10, 10, (1,), np.float32)}
    )
    action_space = gym.spaces.Dict(
        {"motor.action": gym.spaces.Box(-1, 1, (2,), np.float32)}
    )

    def __init__(self, *, truncated=False):
        """Record actions and lifecycle calls."""
        self.actions = []
        self.steps = 0
        self.truncated = truncated
        self.events = []

    def reset(self, *, seed=None, options=None):
        """Start a fresh two-step episode."""
        super().reset(seed=seed)
        self.steps = 0
        return {"torque": np.zeros(1, np.float32)}, {}

    def step(self, action):
        """Record a physical action and return the next reward."""
        self.actions.append(action["motor.action"].copy())
        self.steps += 1
        done = self.steps == 2
        return (
            {"torque": np.array([self.steps], np.float32)},
            float(self.steps),
            done and not self.truncated,
            done and self.truncated,
            {},
        )

    def finish_run(self):
        """Record completion of optimization."""
        self.events.append("finish")

    def close(self):
        """Record environment teardown."""
        self.events.append("close")


@pytest.fixture
def config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Supply explicit small optimizer settings without changing signals."""
    monkeypatch.setattr(olrl.signal, "signal", Mock())
    return {
        "env_wrapper_config": {
            "action_descriptions": {"motor.action": {"type": "continuous"}}
        },
        "model_save_path": str(tmp_path / "models" / "trajectory"),
        "steps": 3,
        "u0": (4, 0.0),
        "seed": 17,
        "lr": 0.03,
        "std": 0.04,
        "s0": 0.5,
        "alpha": 0.8,
        "reward_augmentation": "instantaneous",
    }


@pytest.fixture
def agents_config():
    """Provide empty agent wiring for the mocked environment factory."""
    return AgentsConfig(
        obs_barrier=False, env_agent_rpc_port=0, env_agent_server_name="test"
    )


@pytest.mark.parametrize(
    ("mode", "reward_states"),
    [("instantaneous", [0, 1, 2, 0, 0]), ("cumulative", [0, 1, 3, 3, 3])],
)
@pytest.mark.parametrize("truncated", [False, True])
def test_fixed_horizon_reward_objective(
    mode,
    reward_states,
    truncated,
    config,
    agents_config,
    empty_network_config,
    monkeypatch,
):
    """A padded rollout preserves the physical return in either reward mode."""
    env = _EpisodeEnv(truncated=truncated)
    config["reward_augmentation"] = mode
    monkeypatch.setattr(olrl, "make_env", Mock(return_value=env))
    trajectory = np.tile([2.0, -3.0], (4, 1))

    def optimize(u0, system, rng, **kwargs):
        """Exercise the optimizer-facing rollout and its next reset."""
        states, rewards = system.rollout(trajectory, rng)
        np.testing.assert_array_equal(states[:, 0], [0, 1, 2, 2, 2])
        np.testing.assert_array_equal(states[:, -1], reward_states)
        assert rewards.sum() == pytest.approx(
            3.0
        ), "The OLRL objective must equal the physical episode return"
        np.testing.assert_array_equal(env.actions, [[1, -1], [1, -1]])
        assert all(
            action.dtype == np.float32 for action in env.actions
        ), "Clipped actions must have the environment's declared dtype"
        np.testing.assert_array_equal(system.reset(rng), [0, 0])
        np.testing.assert_array_equal(
            system.f(0, states[0], trajectory[0], rng), [1, 1]
        )
        return trajectory, None, None

    monkeypatch.setattr(olrl, "optimize_trajectory", optimize)
    olrl.launch_olrl_agent(config, agents_config, empty_network_config)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"steps": 0}, "steps must be a positive integer"),
        ({"u0": (0, 0.1)}, "horizon must be a positive integer"),
        ({"u0": (4, -0.1)}, "initial_std must be nonnegative"),
        ({"lr": -0.1}, "lr must be nonnegative"),
        ({"std": float("nan")}, "std must be finite"),
        ({"s0": 0}, "s0 must be positive"),
        ({"alpha": 1.1}, r"alpha must be in \[0, 1\]"),
        ({"reward_augmentation": "unknown"}, "Unknown reward augmentation"),
        (
            {"env_wrapper_config": {"action_descriptions": {}}},
            "requires one continuous action topic",
        ),
        (
            {
                "env_wrapper_config": {
                    "action_descriptions": {
                        "motor.action": {"type": "discrete"}
                    }
                }
            },
            "requires continuous actions",
        ),
    ],
)
def test_invalid_config_rejected_before_startup(
    overrides, message, config, agents_config, empty_network_config, monkeypatch
):
    """Invalid trajectory settings cannot start a physical environment."""
    config.update(overrides)
    make_env = Mock()
    monkeypatch.setattr(olrl, "make_env", make_env)
    with pytest.raises(ValueError, match=message):
        olrl.launch_olrl_agent(config, agents_config, empty_network_config)
    make_env.assert_not_called()


def test_launcher_saves_optimized_trajectory(
    config, agents_config, empty_network_config, monkeypatch
):
    """Save the completed trajectory and finish before closing."""
    env = _EpisodeEnv()
    monkeypatch.setattr(olrl, "make_env", Mock(return_value=env))
    trajectory = np.full((4, 2), 0.25)

    def optimize(u0, system, rng, **kwargs):
        """Check the optimizer inputs and return a known trajectory."""
        np.testing.assert_array_equal(u0, np.zeros((4, 2)))
        assert kwargs == {
            "method": "rls",
            "steps": 3,
            "monitor": None,
            "plot": False,
            "lr": 0.03,
            "std": 0.04,
            "s0": 0.5,
            "alpha": 0.8,
        }, "All requested RLS settings must reach the optimizer"
        return trajectory, None, None

    monkeypatch.setattr(olrl, "optimize_trajectory", optimize)
    olrl.launch_olrl_agent(config, agents_config, empty_network_config)
    np.testing.assert_array_equal(
        np.load(config["model_save_path"] + ".npy", allow_pickle=False),
        trajectory,
    )
    assert env.events == ["finish", "close"], "Completion must precede teardown"


def test_real_optimizer_smoke(
    config, agents_config, empty_network_config, monkeypatch
):
    """Optimize with integer noise and save a finite trajectory."""
    env = _EpisodeEnv()
    config["std"] = 1
    monkeypatch.setattr(olrl, "make_env", Mock(return_value=env))

    olrl.launch_olrl_agent(config, agents_config, empty_network_config)

    trajectory = np.load(config["model_save_path"] + ".npy", allow_pickle=False)
    assert trajectory.shape == (4, 2), "Expected four two-dimensional actions"
    assert np.isfinite(trajectory).all(), "Optimized actions must be finite"
    assert env.events == ["finish", "close"], "Optimization must complete"


@pytest.mark.parametrize(
    "error", [FlowGamesRunDoneError("done"), RuntimeError("failed")]
)
def test_launcher_closes_on_interruption(
    error, config, agents_config, empty_network_config, monkeypatch
):
    """Run-over exits cleanly and unexpected optimizer failures propagate."""
    env = _EpisodeEnv()
    monkeypatch.setattr(olrl, "make_env", Mock(return_value=env))
    monkeypatch.setattr(olrl, "optimize_trajectory", Mock(side_effect=error))
    if isinstance(error, FlowGamesRunDoneError):
        olrl.launch_olrl_agent(config, agents_config, empty_network_config)
    else:
        with pytest.raises(RuntimeError, match="failed"):
            olrl.launch_olrl_agent(config, agents_config, empty_network_config)
    assert env.events == [
        "close"
    ], "Interrupted optimization must close the environment"
    assert not Path(
        config["model_save_path"] + ".npy"
    ).exists(), (
        "An interrupted optimization must not save an incomplete trajectory"
    )
