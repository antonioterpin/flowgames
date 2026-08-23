"""Launcher helpers shared by drag-control SB3 agents."""

from __future__ import annotations

from typing import Any, Protocol, cast

import gymnasium
from stable_baselines3.common.callbacks import BaseCallback

from flowgames.types import ActionValue


class _ActionSpaceWithTopics(Protocol):
    """Protocol for action spaces exposing per-topic subspaces."""

    spaces: dict[str, gymnasium.Space]


class SingleTopicActionEnv(gymnasium.Wrapper):
    """Expose one topic from a FlowGames Dict action space as a Box."""

    def __init__(self, env: Any, action_topic: str) -> None:
        """Wrap a FlowGames environment and retain one action topic."""
        super().__init__(env)
        self._action_topic = action_topic
        action_space = cast(_ActionSpaceWithTopics, env.action_space)
        self.action_space = action_space.spaces[action_topic]

    def step(self, action: ActionValue) -> tuple:
        """Map a Box action back to FlowGames' topic-keyed format."""
        return self.env.step({self._action_topic: action})


class SaveLatestAndBest(BaseCallback):
    """Save the latest model each episode and the best-scoring model."""

    def __init__(
        self,
        latest_path: str,
        best_path: str,
        *,
        algorithm_name: str,
    ) -> None:
        """Remember save targets and the label used for status output."""
        super().__init__()
        self.latest_path = latest_path
        self.best_path = best_path
        self.algorithm_name = algorithm_name
        self.best_score = float("-inf")
        self._episode = 0
        self._reward_sum = 0.0
        self._steps = 0

    def _on_step(self) -> bool:
        """Accumulate rewards and save when the physical episode ends."""
        self._reward_sum += float(self.locals["rewards"][0])
        self._steps += 1
        if not bool(self.locals["dones"][0]):
            return True
        score = self._reward_sum / self._steps if self._steps else 0.0
        self.model.save(self.latest_path)
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.best_path)
            if self.verbose:
                print(
                    f"[{self.algorithm_name}] new best model at episode "
                    f"{self._episode}: mean per-step reward {score:+.4f}"
                )
        self._episode += 1
        self._reward_sum = 0.0
        self._steps = 0
        return True


__all__ = ["SaveLatestAndBest", "SingleTopicActionEnv"]
