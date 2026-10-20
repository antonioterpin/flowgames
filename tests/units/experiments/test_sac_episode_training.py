"""Tests for episode-aligned SAC replay collection and training."""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np
import pytest

from tests.support.optional_dependencies import require_stable_baselines3

require_stable_baselines3()

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import ActionNoise

from experiments.shared.agents.sac.episode_training import (
    SACEpisodeTrainingStrategy,
)
from experiments.shared.agents.sb3 import (
    DeferredResetDummyVecEnv,
    learn_during_resets,
)
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class _SACEnv(gymnasium.Env):
    observation_space = gymnasium.spaces.Box(-10.0, 10.0, (1,), np.float32)
    action_space = gymnasium.spaces.Box(-2.0, 2.0, (1,), np.float32)

    def __init__(
        self,
        events: list[str],
        *,
        episodes: int = 2,
        steps: int = 2,
        truncated: bool = False,
    ) -> None:
        self.events = events
        self.episodes = episodes
        self.steps_per_episode = steps
        self.truncated = truncated
        self.episode = 0
        self.steps = 0
        self.actions: list[np.ndarray] = []

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        if self.episode >= self.episodes:
            self.events.append("reset")
            raise FlowGamesRunDoneError("done")
        self.steps = 0
        return np.array([-float(self.episode)], np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.actions.append(np.array(action, copy=True))
        self.steps += 1
        done = self.steps == self.steps_per_episode
        observation = np.array(
            [10 * self.episode + self.steps], dtype=np.float32
        )
        terminated = done and not self.truncated
        truncated = done and self.truncated
        if done:
            self.episode += 1
            self.events.append("terminal")
        return observation, 1.0, terminated, truncated, {}


class _NoopCallback(BaseCallback):
    def _on_step(self) -> bool:
        return True


class _RecordingCallback(BaseCallback):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def _on_rollout_start(self) -> None:
        self.events.append("rollout_start")

    def _on_step(self) -> bool:
        assert (
            "buffer_actions" in self.locals
        ), "SAC callbacks must receive the normalized replay action."
        self.events.append("callback_step")
        return True

    def _on_rollout_end(self) -> None:
        self.events.append("rollout_end")


class _CountingNoise(ActionNoise):
    def __init__(self) -> None:
        self.calls = 0
        self.resets = 0

    def __call__(self) -> np.ndarray:
        self.calls += 1
        return np.zeros(1, dtype=np.float32)

    def reset(self) -> None:
        self.resets += 1


def _model(env: DeferredResetDummyVecEnv, **kwargs: Any) -> SAC:
    options = {
        "buffer_size": 100,
        "batch_size": 2,
        "learning_starts": 0,
        "train_freq": (1, "episode"),
        "gradient_steps": -1,
        **kwargs,
    }
    return SAC("MlpPolicy", env, **options)


def test_replay_persists_and_training_precedes_reset() -> None:
    """Both physical episodes share replay and train before reset."""
    events: list[str] = []
    env = DeferredResetDummyVecEnv(_SACEnv(events))
    model = _model(env)
    strategy = SACEpisodeTrainingStrategy(model)
    original_record = strategy.record_transition

    def record(*args: Any, **kwargs: Any) -> None:
        original_record(*args, **kwargs)
        assert (
            model.replay_buffer is not None
        ), "SAC must retain one replay buffer throughout collection."
        events.append(f"stored:{model.replay_buffer.pos}")

    strategy.record_transition = record  # type: ignore[method-assign]
    model.train = lambda *, batch_size, gradient_steps: events.append(  # type: ignore[method-assign]
        f"train:{batch_size}:{gradient_steps}"
    )
    learn_during_resets(
        strategy, env, total_timesteps=4, callback=_NoopCallback()
    )

    assert (
        model.replay_buffer is not None
    ), "SAC learning must initialize a replay buffer."
    assert (
        model.replay_buffer.pos == 4
    ), "Replay must retain all transitions from both physical episodes."
    assert (
        model._episode_num == 2
    ), "SAC must count both completed physical episodes."
    assert events == [
        "stored:1",
        "terminal",
        "stored:2",
        "train:2:2",
        "stored:3",
        "terminal",
        "stored:4",
        "train:2:2",
        "reset",
    ], "Each SAC episode must be stored and trained before explicit reset."


def test_actions_use_environment_and_replay_scales() -> None:
    """SAC sends unscaled actions and retains normalized replay actions."""
    env = DeferredResetDummyVecEnv(_SACEnv([], episodes=1, steps=1))
    model = _model(env, learning_starts=10)
    model._setup_learn(total_timesteps=1)
    model.action_space.sample = (  # type: ignore[method-assign]
        lambda: np.array([2.0], np.float32)
    )
    strategy = SACEpisodeTrainingStrategy(model)
    strategy.begin_episode()
    observation = model._last_obs
    assert (
        observation is not None
    ), "SB3 learning setup must initialize the observation before sampling."
    action, callback_locals = strategy.select_action(observation)
    np.testing.assert_allclose(action, [[2.0]])
    np.testing.assert_allclose(callback_locals["actions"], [[2.0]])
    np.testing.assert_allclose(callback_locals["buffer_actions"], [[1.0]])


def _train_calls(
    env: DeferredResetDummyVecEnv, model: SAC, total_timesteps: int
) -> list[int]:
    """Run the episode runner and return the gradient steps of each update.

    Args:
        env: Deferred-reset environment attached to ``model``.
        model: SAC model whose ``train`` is replaced by a recorder.
        total_timesteps: SB3 budget for the run.

    Returns:
        The ``gradient_steps`` argument of every training call, in order.
    """
    calls: list[int] = []
    model.train = lambda *, batch_size, gradient_steps: calls.append(  # type: ignore[method-assign]
        gradient_steps
    )
    learn_during_resets(
        SACEpisodeTrainingStrategy(model),
        env,
        total_timesteps=total_timesteps,
        callback=_NoopCallback(),
    )
    return calls


@pytest.mark.parametrize("train_freq", [(0, "episode"), (0, "step"), -1])
def test_non_positive_train_frequency_is_rejected(train_freq: Any) -> None:
    """A frequency SB3 could never trigger is an error, not a silent skip."""
    env = DeferredResetDummyVecEnv(_SACEnv([], episodes=1, steps=1))
    model = _model(env, train_freq=train_freq)
    with pytest.raises(ValueError, match="must be positive"):
        SACEpisodeTrainingStrategy(model)


@pytest.mark.parametrize(
    ("gradient_steps", "expected"),
    [(-1, [4, 4]), (3, [3, 3]), (0, [])],
)
def test_episode_train_frequency_trains_every_nth_reset_window(
    gradient_steps: int, expected: list[int]
) -> None:
    """``(2, "episode")`` trains every second window on both episodes."""
    env = DeferredResetDummyVecEnv(_SACEnv([], episodes=5, steps=2))
    model = _model(
        env, train_freq=(2, "episode"), gradient_steps=gradient_steps
    )
    # Five episodes: windows 2 and 4 train, windows 1, 3, and 5 do not; with
    # gradient_steps=-1 each update covers the two episodes' four transitions.
    assert _train_calls(env, model, total_timesteps=10) == expected, (
        "Episode-unit rounds must complete every n physical episodes with "
        "SB3's gradient-step semantics"
    )


@pytest.mark.parametrize(
    ("gradient_steps", "expected"),
    [(-1, [3, 6]), (2, [2, 4]), (0, [])],
)
def test_step_train_frequency_defers_rounds_to_the_reset_window(
    gradient_steps: int, expected: list[int]
) -> None:
    """``(3, "step")`` rounds completed mid-episode train at the next reset."""
    env = DeferredResetDummyVecEnv(_SACEnv([], episodes=2, steps=5))
    model = _model(env, train_freq=(3, "step"), gradient_steps=gradient_steps)
    # Rounds end at transitions 3, 6, and 9: one in the first episode, two
    # in the second; the partial round carries over like SB3's collector.
    assert _train_calls(env, model, total_timesteps=10) == expected, (
        "Step-unit rounds must be accrued per transition and run in the "
        "reset window with SB3's gradient-step semantics"
    )


def test_step_rounds_during_warm_up_are_skipped_not_deferred() -> None:
    """A round triggered before ``learning_starts`` never trains, as in SB3."""
    env = DeferredResetDummyVecEnv(_SACEnv([], episodes=1, steps=6))
    model = _model(env, train_freq=(2, "step"), learning_starts=3)
    # Rounds end at timesteps 2 (still warming up), 4, and 6.
    assert _train_calls(env, model, total_timesteps=6) == [
        4
    ], "Only rounds triggered past learning_starts contribute updates"


@pytest.mark.parametrize(
    ("learning_starts", "gradient_steps", "expected"),
    [(10, -1, []), (0, 0, []), (0, 3, [3]), (0, -1, [5])],
)
def test_learning_starts_and_gradient_step_semantics(
    learning_starts: int,
    gradient_steps: int,
    expected: list[int],
) -> None:
    """Warm-up, zero, fixed, and per-transition updates match SB3."""
    env = DeferredResetDummyVecEnv(_SACEnv([], episodes=1, steps=1))
    model = _model(
        env,
        learning_starts=learning_starts,
        gradient_steps=gradient_steps,
    )
    model.num_timesteps = 5
    calls: list[int] = []
    model.train = lambda *, batch_size, gradient_steps: calls.append(  # type: ignore[method-assign]
        gradient_steps
    )
    strategy = SACEpisodeTrainingStrategy(model)
    strategy.finalize_episode(5)
    strategy.finish_episode()
    assert (
        calls == expected
    ), "SAC update counts must honor warm-up and gradient_steps semantics."


@pytest.mark.parametrize("truncated", [False, True])
def test_terminal_observation_and_timeout_reach_replay(
    truncated: bool,
) -> None:
    """Replay stores physical terminal observations and timeout metadata."""
    env = DeferredResetDummyVecEnv(
        _SACEnv([], episodes=1, steps=1, truncated=truncated)
    )
    model = _model(env, learning_starts=10)
    learn_during_resets(
        SACEpisodeTrainingStrategy(model),
        env,
        total_timesteps=1,
        callback=_NoopCallback(),
    )
    assert (
        model.replay_buffer is not None
    ), "Terminal SAC collection must initialize replay storage."
    np.testing.assert_allclose(model.replay_buffer.next_observations[0, 0], [1])
    assert bool(
        model.replay_buffer.dones[0, 0]
    ), "Replay must mark the physical episode's terminal transition done."
    assert (
        bool(model.replay_buffer.timeouts[0, 0]) is truncated
    ), "Replay timeout metadata must distinguish truncation from termination."


def test_action_noise_and_callback_lifecycle() -> None:
    """Exploration bookkeeping and callbacks follow one SAC rollout."""
    events: list[str] = []
    noise = _CountingNoise()
    env = DeferredResetDummyVecEnv(_SACEnv(events, episodes=1, steps=2))
    model = _model(env, action_noise=noise, learning_starts=0)
    resets_before_learn = noise.resets
    model.train = lambda **kwargs: events.append(  # type: ignore[method-assign]
        "train"
    )
    learn_during_resets(
        SACEpisodeTrainingStrategy(model),
        env,
        total_timesteps=2,
        callback=_RecordingCallback(events),
    )
    assert (
        noise.calls == 2
    ), "SAC action noise must be sampled once for each environment step."
    # SB3 resets noise once when a new learn call starts; the strategy resets
    # it again when the sole environment reaches its terminal transition.
    assert (
        noise.resets == resets_before_learn + 2
    ), "Action noise must reset at learning start and the episode boundary."
    assert events == [
        "rollout_start",
        "callback_step",
        "terminal",
        "callback_step",
        "rollout_end",
        "train",
        "reset",
    ], "SAC callbacks and training must complete before explicit reset."


def test_real_sac_train_updates_native_counter() -> None:
    """Native SAC optimization executes inside the reset window."""
    events: list[str] = []
    env = DeferredResetDummyVecEnv(_SACEnv(events, episodes=1, steps=2))
    model = _model(env, gradient_steps=1)
    original_train = model.train
    target_parameters_before = [
        parameter.detach().clone()
        for parameter in model.critic_target.parameters()
    ]

    def train(*, batch_size: int, gradient_steps: int) -> None:
        original_train(batch_size=batch_size, gradient_steps=gradient_steps)
        events.append("train")

    model.train = train  # type: ignore[method-assign]
    learn_during_resets(
        SACEpisodeTrainingStrategy(model),
        env,
        total_timesteps=2,
        callback=_NoopCallback(),
    )
    assert events[-2:] == [
        "train",
        "reset",
    ], "Native SAC training must finish before the physical reset."
    assert (
        model._n_updates == 1
    ), "One native SAC gradient step must increment _n_updates once."
    assert any(
        not before.equal(after)
        for before, after in zip(
            target_parameters_before,
            model.critic_target.parameters(),
            strict=True,
        )
    ), "Native SAC training must update the target critic."
