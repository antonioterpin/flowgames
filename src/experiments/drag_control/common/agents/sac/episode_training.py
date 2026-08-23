"""SAC collection and training for the shared physical-episode runner."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.type_aliases import TrainFreq
from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs


class SACEpisodeTrainingStrategy:
    """Store SAC transitions continuously and train during physical resets.

    One model-owned replay buffer is used for the complete process, so samples
    from earlier FlowGames episodes remain available to later updates. SB3's
    model archive deliberately excludes replay data: ``SAC.save()`` followed
    by ``SAC.load()`` restores model state, but not replay history from a
    previous process.
    """

    tb_log_name = "SAC"

    def __init__(self, model: SAC, *, log_interval: int = 4) -> None:
        """Attach a SAC model configured for one episode per rollout.

        Raises:
            ValueError: If ``train_freq`` is not ``(1, "episode")``.
        """
        train_freq = model.train_freq
        if isinstance(train_freq, TrainFreq):
            frequency = train_freq.frequency
            unit = train_freq.unit.value
        elif isinstance(train_freq, tuple):
            frequency, unit = train_freq
        else:
            frequency, unit = train_freq, "step"
        if frequency != 1 or unit != "episode":
            raise ValueError(
                "FlowGames episode-aligned SAC requires "
                "train_freq=(1, 'episode'); got "
                f"({frequency}, {unit!r})."
            )
        self.model = model
        self.log_interval = log_interval
        self._episode_steps = 0
        self._buffer_action: np.ndarray | None = None

    def begin_episode(self) -> None:
        """Prepare SAC inference and exploration state for one rollout."""
        self.model.policy.set_training_mode(False)
        self._episode_steps = 0
        self._buffer_action = None
        if self.model.use_sde:
            self.model.actor.reset_noise(self.model.n_envs)

    def select_action(
        self, observation: VecEnvObs
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Use SB3's warm-up, action scaling, and exploration behavior."""
        del observation
        if (
            self.model.use_sde
            and self.model.sde_sample_freq > 0
            and self._episode_steps % self.model.sde_sample_freq == 0
        ):
            self.model.actor.reset_noise(self.model.n_envs)
        action, buffer_action = self.model._sample_action(
            self.model.learning_starts,
            self.model.action_noise,
            self.model.n_envs,
        )
        self._episode_steps += 1
        self._buffer_action = buffer_action
        return action, {
            "actions": action,
            "buffer_actions": buffer_action,
        }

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
        """Store one transition using SB3's replay-buffer adapter."""
        del observation, episode_starts
        assert (
            self._buffer_action is not None
        ), "SAC must select an action before recording its transition."
        assert (
            self.model.replay_buffer is not None
        ), "SAC learning setup must create a replay buffer."
        assert isinstance(
            next_observation, (np.ndarray, dict)
        ), "SAC replay observations must be arrays or dictionaries of arrays."
        self.model._store_transition(
            self.model.replay_buffer,
            self._buffer_action,
            next_observation,
            rewards,
            dones,
            infos,
        )
        self._buffer_action = None
        self.model._on_step()

        if bool(dones[0]):
            self.model._episode_num += 1
            if self.model.action_noise is not None:
                self.model.action_noise.reset()
            if (
                self.log_interval > 0
                and self.model._episode_num % self.log_interval == 0
            ):
                self.model.dump_logs()

    def finalize_episode(self, episode_steps: int) -> bool:
        """Retain the collected rollout length for reset-window updates."""
        self._episode_steps = episode_steps
        return True

    def finish_episode(self) -> None:
        """Run native SAC updates after the rollout-end callback."""
        if not (
            self.model.num_timesteps > 0
            and self.model.num_timesteps > self.model.learning_starts
        ):
            return
        gradient_steps = self.model.gradient_steps
        if gradient_steps < 0:
            gradient_steps = self._episode_steps
        if gradient_steps > 0:
            # Native SAC.train owns _n_updates, entropy updates, optimizers,
            # and target-network update scheduling.
            self.model.train(
                batch_size=self.model.batch_size,
                gradient_steps=gradient_steps,
            )


__all__ = ["SACEpisodeTrainingStrategy"]
