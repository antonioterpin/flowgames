"""Algorithm-neutral contract test for the shared SB3 episode runner."""

from __future__ import annotations

from typing import Any

import gymnasium
import numpy as np

from tests.support.optional_dependencies import require_stable_baselines3

require_stable_baselines3()

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from experiments.shared.agents.sb3 import (
    DeferredResetDummyVecEnv,
    learn_during_resets,
)
from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class _TerminalEnv(gymnasium.Env):
    """Two-step environment that ends the run at the following reset."""

    observation_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)
    action_space = gymnasium.spaces.Box(-1.0, 1.0, (1,), np.float32)

    def __init__(self, events: list[str]) -> None:
        """Store the event sink and initialize episode state.

        Args:
            events: Mutable sequence recording lifecycle operations.
        """
        self.events = events
        self.steps = 0
        self.started = False

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start once, then report that no further episode exists.

        Args:
            seed: Optional Gymnasium random seed.
            options: Optional Gymnasium reset options.

        Returns:
            Initial observation and empty reset information.

        Raises:
            FlowGamesRunDoneError: On the explicit post-training reset.
        """
        del options
        super().reset(seed=seed)
        if self.started:
            self.events.append("reset")
            raise FlowGamesRunDoneError("run complete")
        self.started = True
        return np.zeros(1, np.float32), {}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Advance and terminate on the second transition.

        Args:
            action: Ignored vector action.

        Returns:
            Observation, reward, termination flags, and empty information.
        """
        del action
        self.steps += 1
        return np.ones(1, np.float32), 1.0, self.steps == 2, False, {}


class _FakeStrategy:
    """Non-PPO strategy used only to exercise the generic protocol."""

    tb_log_name = "fake"

    def __init__(self, model: PPO, events: list[str]) -> None:
        """Attach an SB3 model shell and event sink.

        Args:
            model: Model supplying common SB3 lifecycle state.
            events: Mutable sequence recording strategy operations.
        """
        self.model = model
        self.events = events

    def begin_episode(self) -> None:
        """Record the start of collection."""
        self.events.append("begin")

    def select_action(
        self, observation: Any
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return a fixed action without PPO collection data.

        Args:
            observation: Current observation, unused by this fake strategy.

        Returns:
            Fixed zero-valued environment action.
        """
        del observation
        action = np.zeros((1, 1), np.float32)
        return action, {"actions": action}

    def record_transition(
        self,
        observation: Any,
        *,
        next_observation: Any,
        rewards: np.ndarray,
        dones: np.ndarray,
        infos: list[dict[str, Any]],
        episode_starts: np.ndarray,
    ) -> None:
        """Record receipt of a generic transition.

        Args:
            observation: Observation used for the transition.
            next_observation: Observation returned by the environment.
            rewards: Vectorized transition rewards.
            dones: Vectorized terminal flags.
            infos: Per-environment transition metadata.
            episode_starts: SB3 episode-start markers.
        """
        del observation, next_observation, rewards, dones, infos, episode_starts
        self.events.append("record")

    def finalize_episode(self, episode_steps: int) -> bool:
        """Record finalization and permit training.

        Args:
            episode_steps: Number of collected transitions.

        Returns:
            True, allowing the runner to invoke the callback and training.
        """
        self.events.append(f"finalize:{episode_steps}")
        return True

    def finish_episode(self) -> None:
        """Record reset-window training."""
        self.events.append("finish")


class _Callback(BaseCallback):
    """Record the generic rollout-end callback."""

    def __init__(self, events: list[str]) -> None:
        """Store the event sink.

        Args:
            events: Mutable sequence recording lifecycle operations.
        """
        super().__init__()
        self.events = events

    def _on_step(self) -> bool:
        """Continue collection.

        Returns:
            True so the episode completes.
        """
        return True

    def _on_rollout_end(self) -> None:
        """Record rollout completion."""
        self.events.append("rollout_end")


def test_runner_uses_only_the_strategy_protocol() -> None:
    """A fake strategy completes collection, finalization, and training."""
    events: list[str] = []
    env = DeferredResetDummyVecEnv(_TerminalEnv(events))
    model = PPO("MlpPolicy", env, n_steps=2, batch_size=2, n_epochs=1)
    learn_during_resets(
        _FakeStrategy(model, events),
        env,
        total_timesteps=99,
        callback=_Callback(events),
    )
    assert events == [
        "begin",
        "record",
        "record",
        "finalize:2",
        "rollout_end",
        "finish",
        "reset",
    ], "The shared runner must delegate algorithm behavior to its strategy."
