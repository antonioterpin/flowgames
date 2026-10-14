"""Tests for the generic SB3 physical-episode runner."""

from __future__ import annotations

from types import SimpleNamespace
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

from experiments.drag_control.common.agents.sb3 import (
    DeferredResetDummyVecEnv,
    learn_during_resets,
)


class _EpisodesEnv(gymnasium.Env):
    observation_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def __init__(self, events: list[str], episode_steps: int = 1) -> None:
        self.events = events
        self.episode_steps = episode_steps
        self.steps = 0
        self.resets = 0

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        super().reset(seed=seed)
        self.resets += 1
        self.steps = 0
        self.events.append("reset")
        return np.zeros(1, np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        del action
        self.steps += 1
        done = self.steps == self.episode_steps
        if done:
            self.events.append("terminal")
        return np.ones(1, np.float32), 1.0, done, False, {}


class _Strategy:
    tb_log_name = "test"

    def __init__(self, model: PPO, events: list[str]) -> None:
        self.model = model
        self.events = events

    def begin_episode(self) -> None:
        self.events.append("begin")

    def select_action(
        self, observation: Any
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del observation
        action = np.zeros((1, 1), np.float32)
        return action, {"actions": action}

    def record_transition(
        self,
        observation: Any,
        rewards: np.ndarray,
        dones: np.ndarray,
        infos: list[dict[str, Any]],
        episode_starts: np.ndarray,
    ) -> None:
        del observation, rewards, dones, infos, episode_starts
        self.events.append("record")

    def finalize_episode(self, episode_steps: int) -> bool:
        del episode_steps
        self.events.append("finalize")
        return True

    def finish_episode(self) -> None:
        self.events.append("finish")


class _Callback(BaseCallback):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def _on_rollout_start(self) -> None:
        self.events.append("rollout_start")

    def _on_step(self) -> bool:
        self.events.append("callback_step")
        return True

    def _on_rollout_end(self) -> None:
        self.events.append("rollout_end")


def test_generic_order_and_timestep_budget() -> None:
    """A full episode trains before reset and the budget stops the loop."""
    events: list[str] = []
    raw_env = _EpisodesEnv(events, episode_steps=2)
    env = DeferredResetDummyVecEnv(raw_env)
    model = PPO("MlpPolicy", env, n_steps=2, batch_size=2, n_epochs=1)

    learn_during_resets(
        _Strategy(model, events),
        env,
        total_timesteps=2,
        callback=_Callback(events),
    )

    assert model.num_timesteps == 2, "The timestep budget must stop collection."
    assert events == [
        "reset",
        "begin",
        "rollout_start",
        "callback_step",
        "record",
        "terminal",
        "callback_step",
        "record",
        "finalize",
        "rollout_end",
        "finish",
        "reset",
    ], "The runner must train before releasing readiness through reset."


def test_runner_rejects_multiple_environments() -> None:
    """One physical facility cannot be represented by multiple VecEnvs."""
    env = cast(
        DeferredResetDummyVecEnv,
        SimpleNamespace(num_envs=2),
    )
    with pytest.raises(ValueError, match="exactly one"):
        learn_during_resets(
            cast(Any, object()),
            env,
            total_timesteps=1,
            callback=cast(Any, object()),
        )
