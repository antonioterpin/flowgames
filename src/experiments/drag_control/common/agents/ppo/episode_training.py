"""PPO collection and training for the shared physical-episode runner."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import goggles as gg
import gymnasium
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs

from experiments.drag_control.common.agents.sb3 import (
    DeferredResetDummyVecEnv,
    learn_during_resets,
)

logger = gg.get_logger(
    "flowgames.experiments.drag_control.ppo_episode_training",
    scope="flowgames.experiments.drag_control.ppo_episode_training",
)


@dataclass(frozen=True)
class _EpisodeRecord:
    """One transition in the format consumed by ``RolloutBuffer.add``.

    Attributes:
        observation: Observation preceding the selected action.
        action: Original PPO action stored for optimization.
        reward: Reward, including any time-limit bootstrap adjustment.
        episode_start: SB3 episode-start marker for the observation.
        value: Value estimate from action selection.
        log_prob: Action log probability from action selection.
    """

    observation: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    episode_start: np.ndarray
    value: torch.Tensor
    log_prob: torch.Tensor


class PPOEpisodeTrainingStrategy:
    """Collect exact physical episodes and train PPO during their reset.

    The adapter preserves PPO's pre-refactor rollout construction, callback
    boundary, optimization timing, and logging counter.
    """

    tb_log_name = "PPO"

    def __init__(self, model: PPO) -> None:
        """Attach the PPO model whose rollout buffer will be replaced.

        Args:
            model: Initialized PPO model attached to the shared environment.
        """
        self.model = model
        self._records: list[_EpisodeRecord] = []
        self._episode_steps = 0
        self._iteration = 0
        self._pending_action: (
            tuple[np.ndarray, torch.Tensor, torch.Tensor] | None
        ) = None

    def begin_episode(self) -> None:
        """Prepare policy inference and a fresh episode record list.

        Side Effects:
            Switches the policy to inference mode and resets SDE noise using
            the same schedule as the pre-refactor collector.
        """
        self.model.policy.set_training_mode(False)
        self._records = []
        self._episode_steps = 0
        self._pending_action = None
        if self.model.use_sde:
            self.model.policy.reset_noise(self.model.n_envs)

    def select_action(
        self, observation: VecEnvObs
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Sample a PPO action and retain its training quantities.

        Args:
            observation: Current vectorized environment observation.

        Returns:
            Environment action and PPO's original callback locals.
        """
        if (
            self.model.use_sde
            and self.model.sde_sample_freq > 0
            and self._episode_steps % self.model.sde_sample_freq == 0
        ):
            self.model.policy.reset_noise(self.model.n_envs)
        with torch.no_grad():
            assert isinstance(
                observation, (np.ndarray, dict)
            ), "PPO observations must be arrays or dictionaries of arrays."
            ppo_observation = cast(
                np.ndarray | dict[str, np.ndarray], observation
            )
            obs_tensor = obs_as_tensor(ppo_observation, self.model.device)
            actions, values, log_probs = self.model.policy(obs_tensor)
        buffer_action = actions.cpu().numpy()
        env_action = buffer_action
        if isinstance(self.model.action_space, gymnasium.spaces.Box):
            if self.model.policy.squash_output:
                env_action = self.model.policy.unscale_action(env_action)
            else:
                env_action = np.clip(
                    env_action,
                    self.model.action_space.low,
                    self.model.action_space.high,
                )
        self._episode_steps += 1
        self._pending_action = (
            buffer_action,
            values.detach().clone(),
            log_probs.detach().clone(),
        )
        return (
            env_action,
            {
                "actions": buffer_action,
                "values": values,
                "log_probs": log_probs,
                "obs_tensor": obs_tensor,
                "clipped_actions": env_action,
                "records": self._records,
            },
        )

    def record_transition(
        self,
        observation: VecEnvObs,
        *,
        next_observation: VecEnvObs,
        rewards: np.ndarray,
        dones: np.ndarray,
        infos: list[dict[str, Any]],
        episode_starts: np.ndarray,
    ) -> None:
        """Retain a PPO transition, including timeout value bootstrap.

        Args:
            observation: Observation used to select the pending PPO action.
            next_observation: Environment result, unused by on-policy PPO.
            rewards: Vectorized rewards returned by the environment.
            dones: Vectorized terminal flags.
            infos: Per-environment transition metadata.
            episode_starts: SB3 markers for the current observation.
        """
        del next_observation
        assert (
            self._pending_action is not None
        ), "PPO must select an action before recording its transition."
        buffer_action, value, log_prob = self._pending_action
        for index, done in enumerate(dones):
            if (
                done
                and infos[index].get("terminal_observation") is not None
                and infos[index].get("TimeLimit.truncated", False)
            ):
                terminal_obs = self.model.policy.obs_to_tensor(
                    infos[index]["terminal_observation"]
                )[0]
                with torch.no_grad():
                    terminal_value = self.model.policy.predict_values(
                        terminal_obs
                    )[0]
                rewards[index] += self.model.gamma * terminal_value

        self._records.append(
            _EpisodeRecord(
                observation=np.array(observation, copy=True),
                action=np.array(buffer_action, copy=True),
                reward=np.array(rewards, copy=True),
                episode_start=np.array(episode_starts, copy=True),
                value=value,
                log_prob=log_prob,
            )
        )
        self._pending_action = None

    def finalize_episode(self, episode_steps: int) -> bool:
        """Build PPO's exact-size rollout before the rollout-end callback.

        Args:
            episode_steps: Transitions collected in the physical episode.

        Returns:
            True when the rollout was finalized, or False for the pre-existing
            unsupported one-transition episode case.
        """
        if episode_steps < 2:
            logger.warning(
                "Skipping PPO update for pathological episode with "
                f"{episode_steps} transition(s)."
            )
            return False
        self.model.rollout_buffer = _build_episode_rollout_buffer(
            self.model, self._records
        )
        return True

    def finish_episode(self) -> None:
        """Optimize and log PPO after the rollout-end callback.

        Side Effects:
            Updates PPO, advances the trained-rollout counter, and emits the
            same per-rollout log as the pre-refactor implementation.
        """
        self._iteration += 1
        self.model.train()
        self.model.dump_logs(self._iteration)


def _build_episode_rollout_buffer(
    model: PPO, records: list[_EpisodeRecord]
) -> RolloutBuffer:
    """Build and terminal-finalize an exact-size SB3 rollout buffer.

    Args:
        model: PPO model supplying spaces and GAE parameters.
        records: Every valid transition from one physical episode.

    Returns:
        Full exact-size rollout buffer ready for ``PPO.train``.

    Raises:
        ValueError: If ``records`` is empty.
    """
    if not records:
        raise ValueError("Cannot build a rollout buffer for an empty episode.")
    buffer = RolloutBuffer(
        buffer_size=len(records),
        observation_space=model.observation_space,
        action_space=model.action_space,
        device=model.device,
        gamma=model.gamma,
        gae_lambda=model.gae_lambda,
        n_envs=model.n_envs,
    )
    for record in records:
        buffer.add(
            record.observation,
            record.action,
            record.reward,
            record.episode_start,
            record.value,
            record.log_prob,
        )
    assert buffer.full, "The exact-size PPO rollout buffer must be full."
    buffer.compute_returns_and_advantage(
        last_values=records[-1].value.new_zeros(model.n_envs),
        dones=np.ones(model.n_envs, dtype=bool),
    )
    return buffer


__all__ = [
    "DeferredResetDummyVecEnv",
    "PPOEpisodeTrainingStrategy",
    "learn_during_resets",
]
