"""Launcher helpers shared by drag-control SB3 agents."""

from __future__ import annotations

from typing import Any, Protocol, cast

import goggles as gg
import gymnasium
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback

from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError
from flowgames.types import ActionValue

progress = gg.get_logger(__name__, scope="flowgames.experiments")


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
                progress.info(
                    f"[{self.algorithm_name}] new best model at episode "
                    f"{self._episode}: mean per-step reward {score:+.4f}"
                )
        self._episode += 1
        self._reward_sum = 0.0
        self._steps = 0
        return True


def evaluate_saved_model(
    load_path: str,
    env: Any,
    *,
    algorithm: type[BaseAlgorithm],
    log_name: str,
) -> list[float]:
    """Run deterministic episodes from a saved model until the run ends.

    Logs each episode's mean per-step reward in the oracle's format, so an
    evaluated policy reads directly against the calibration tables.

    Args:
        load_path: Path of the saved SB3 model archive.
        env: The wrapped FlowGames environment to roll out in.
        algorithm: SB3 algorithm class the archive was saved with.
        log_name: Logger suffix naming the agent (e.g. ``"ppo_eval"``).

    Returns:
        The mean per-step reward of every completed episode, in order.
    """
    import goggles as gg  # noqa: PLC0415 - logger only used on this path

    logger = gg.get_logger(
        f"flowgames.experiments.drag_control.{log_name}",
        scope=f"flowgames.experiments.drag_control.{log_name}",
    )
    model = algorithm.load(load_path, env=env, device="cpu")
    means: list[float] = []
    try:
        obs, _ = env.reset()
        rewards: list[float] = []
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            rewards.append(float(reward))
            if terminated or truncated:
                mean = sum(rewards) / len(rewards) if rewards else 0.0
                logger.info(
                    f"eval episode {len(means)}: mean per-step reward "
                    f"{mean:+.4f} over {len(rewards)} steps"
                )
                means.append(mean)
                obs, _ = env.reset()
                rewards = []
    except FlowGamesRunDoneError:
        logger.info(f"eval run over after {len(means)} episode(s).")
    finally:
        env.close()
    return means


__all__ = ["SaveLatestAndBest", "SingleTopicActionEnv", "evaluate_saved_model"]
