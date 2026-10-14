"""Unit tests for episode-aligned drag-control PPO training helpers."""

from __future__ import annotations

from typing import Any, cast

import gymnasium
import numpy as np
import pytest

pytest.importorskip("torch", reason="Requires the stable-baselines3 extra")
pytest.importorskip(
    "stable_baselines3", reason="Requires the stable-baselines3 extra"
)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from torch import Tensor

from experiments.drag_control.common.agents.ppo.episode_training import (
    DeferredResetDummyVecEnv,
    PPOEpisodeTrainingStrategy,
    _build_episode_rollout_buffer,
    _EpisodeRecord,
    learn_during_resets,
)
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class _TerminalEnv(gymnasium.Env):
    """Tiny environment exposing reset counts and terminal behavior."""

    observation_space = gymnasium.spaces.Box(
        low=-1.0, high=1.0, shape=(2,), dtype=np.float32
    )
    action_space = gymnasium.spaces.Box(
        low=-1.0, high=1.0, shape=(1,), dtype=np.float32
    )

    def __init__(self, *, truncated: bool = False) -> None:
        """Start with no reset and choose the terminal flag flavor."""
        self.reset_calls = 0
        self.truncated = truncated

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return a fixed observation and expose seed/options in reset info."""
        super().reset(seed=seed)
        self.reset_calls += 1
        return np.zeros(2, dtype=np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Terminate on every action."""
        del action
        return (
            np.ones(2, dtype=np.float32),
            1.0,
            not self.truncated,
            self.truncated,
            {},
        )


@pytest.mark.parametrize("truncated", [False, True])
def test_terminal_step_is_returned_before_reset(truncated: bool) -> None:
    """Deferred VecEnv preserves terminal info without implicit reset."""
    raw_env = _TerminalEnv(truncated=truncated)
    env = DeferredResetDummyVecEnv(raw_env)
    env.reset()
    assert raw_env.reset_calls == 1, "Initial VecEnv reset must reach raw env."

    obs, rewards, dones, infos = env.step(np.zeros((1, 1), dtype=np.float32))

    assert raw_env.reset_calls == 1, "Terminal step must not auto-reset."
    assert dones.tolist() == [True], "Terminal step must return done."
    assert rewards.tolist() == [1.0], "Terminal reward must be preserved."
    terminal_obs = cast(np.ndarray, obs)
    np.testing.assert_array_equal(terminal_obs[0], np.ones(2, dtype=np.float32))
    np.testing.assert_array_equal(
        infos[0]["terminal_observation"], np.ones(2, dtype=np.float32)
    )
    assert (
        infos[0]["TimeLimit.truncated"] is truncated
    ), "VecEnv must preserve SB3 time-limit semantics."
    with pytest.raises(RuntimeError, match="must be reset"):
        env.step(np.zeros((1, 1), dtype=np.float32))

    reset_obs = env.reset()
    assert (
        raw_env.reset_calls == 2
    ), "Explicit post-training reset must run once."
    reset_array = cast(np.ndarray, reset_obs)
    np.testing.assert_array_equal(reset_array[0], np.zeros(2, dtype=np.float32))


def test_exact_size_rollout_buffer_trains_with_nonstandard_length() -> None:
    """Real PPO training consumes a 17-step episode despite n_steps=8."""
    env = DeferredResetDummyVecEnv(_TerminalEnv())
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=8, n_epochs=1)
    model._setup_learn(total_timesteps=17)
    records = [
        _EpisodeRecord(
            observation=np.full((1, 2), i / 17, dtype=np.float32),
            action=np.zeros((1, 1), dtype=np.float32),
            reward=np.ones(1, dtype=np.float32),
            episode_start=np.array([i == 0]),
            value=Tensor([0.0]),
            log_prob=Tensor([0.0]),
        )
        for i in range(17)
    ]

    buffer = _build_episode_rollout_buffer(model, records)
    assert buffer.buffer_size == 17, "Buffer must exactly match episode length."
    assert buffer.full, "Exact-size buffer must be full."
    assert buffer.observations.shape == (
        17,
        1,
        2,
    ), "Observation buffer shape must retain step and env dimensions."
    assert buffer.actions.shape == (
        17,
        1,
        1,
    ), "Action buffer shape must retain step and env dimensions."
    assert np.isfinite(buffer.advantages).all(), "GAE must remain finite."
    assert np.isfinite(buffer.returns).all(), "Returns must remain finite."

    model.rollout_buffer = buffer
    model.train()


class _OneEpisodeEnv(_TerminalEnv):
    """Terminate after three steps and end the run at the following reset."""

    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events
        self.steps = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if self.reset_calls:
            self.events.append("reset")
            raise FlowGamesRunDoneError("run complete")
        return super().reset(seed=seed, options=options)

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        self.steps += 1
        done = self.steps == 3
        if done:
            self.events.append("terminal")
        return np.ones(2, dtype=np.float32), 1.0, done, False, {}


class _RecordingCallback(BaseCallback):
    """Verify and record PPO's pre-refactor rollout-end ordering."""

    def __init__(self, events: list[str]) -> None:
        """Store the ordered event sink.

        Args:
            events: Mutable sequence recording lifecycle operations.
        """
        super().__init__()
        self.events = events

    def _on_step(self) -> bool:
        return True

    def _on_rollout_end(self) -> None:
        """Require a finalized PPO buffer before recording rollout end."""
        model = cast(PPO, self.model)
        assert (
            model.rollout_buffer.full
        ), "PPO must finalize its buffer before the rollout-end callback."
        self.events.append("rollout_end")


def test_episode_is_finalized_and_trained_before_final_reset() -> None:
    """One physical episode drives buffer, train, then run-ending reset."""
    events: list[str] = []
    env = DeferredResetDummyVecEnv(_OneEpisodeEnv(events))
    model = PPO("MlpPolicy", env, n_steps=8, batch_size=2, n_epochs=1)
    model.train = lambda: events.append("train")  # type: ignore[method-assign]
    model.dump_logs = lambda iteration: events.append(  # type: ignore[method-assign]
        f"log:{iteration}"
    )
    model._update_current_progress_remaining = (  # type: ignore[method-assign]
        lambda _timesteps, _total: events.append("progress")
    )

    learn_during_resets(
        PPOEpisodeTrainingStrategy(model),
        env,
        total_timesteps=3,
        callback=_RecordingCallback(events),
    )

    assert (
        model.rollout_buffer.buffer_size == 3
    ), "The rollout buffer must match the physical episode length."
    assert events == [
        "terminal",
        "rollout_end",
        "progress",
        "train",
        "log:1",
        "reset",
    ], "PPO lifecycle ordering must match the pre-refactor implementation."
