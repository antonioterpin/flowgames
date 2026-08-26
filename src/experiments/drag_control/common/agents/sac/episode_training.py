"""SAC collection and training for the shared physical-episode runner."""

from __future__ import annotations

from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.type_aliases import (
    TrainFreq,
    TrainFrequencyUnit,
)
from stable_baselines3.common.vec_env.base_vec_env import VecEnvObs


class ResetWindowSchedule:
    """Map SB3's ``train_freq`` onto updates applied in the reset window.

    SB3 interleaves collection and optimization: with ``(n, "step")`` it
    pauses collection every ``n`` transitions to run ``gradient_steps``
    updates (``n`` of them when ``gradient_steps=-1``); with
    ``(n, "episode")`` it does so after every ``n`` episodes, running
    ``gradient_steps`` updates or, for ``-1``, one per transition collected
    since the previous training. A round whose trigger arrives while
    ``num_timesteps`` has not passed ``learning_starts`` is skipped, not
    deferred. FlowGames never pauses the physical loop, so this schedule
    accrues the same rounds while the episode runs and hands their update
    count to the reset window that follows.

    Attributes:
        frequency: ``train_freq`` count.
        unit: ``train_freq`` unit.
        gradient_steps: SB3 ``gradient_steps``; ``-1`` means one update per
            collected transition.
    """

    def __init__(
        self, frequency: int, unit: TrainFrequencyUnit, gradient_steps: int
    ) -> None:
        """Validate and retain the SB3 training frequency.

        Args:
            frequency: ``train_freq`` count.
            unit: ``train_freq`` unit.
            gradient_steps: SB3 ``gradient_steps``.

        Raises:
            ValueError: If ``frequency`` is not positive.
        """
        if frequency < 1:
            raise ValueError(
                f"train_freq frequency must be positive; got {frequency}."
            )
        self.frequency = frequency
        self.unit = unit
        self.gradient_steps = gradient_steps
        # Transitions collected since the last training round.
        self._rollout_steps = 0
        # Episodes collected since the last training round (episode unit).
        self._rollout_episodes = 0
        # Updates accrued by step rounds completed during the episode.
        self._pending_updates = 0

    def _round_updates(
        self, collected: int, *, num_timesteps: int, learning_starts: int
    ) -> int:
        """Return the updates one completed round contributes.

        Args:
            collected: Transitions collected in the round.
            num_timesteps: Model timestep count at the round's trigger.
            learning_starts: Model warm-up threshold.

        Returns:
            Zero before the warm-up ends or for ``gradient_steps=0``.
        """
        if not (num_timesteps > 0 and num_timesteps > learning_starts):
            return 0
        if self.gradient_steps < 0:
            return collected
        return self.gradient_steps

    def on_transition(
        self, *, num_timesteps: int, learning_starts: int
    ) -> None:
        """Account for one stored transition (step unit only).

        Args:
            num_timesteps: Model timestep count, already advanced for the
                transition.
            learning_starts: Model warm-up threshold.
        """
        if self.unit is not TrainFrequencyUnit.STEP:
            return
        self._rollout_steps += 1
        if self._rollout_steps >= self.frequency:
            self._pending_updates += self._round_updates(
                self._rollout_steps,
                num_timesteps=num_timesteps,
                learning_starts=learning_starts,
            )
            self._rollout_steps = 0

    def on_episode_end(
        self, episode_steps: int, *, num_timesteps: int, learning_starts: int
    ) -> int:
        """Return the gradient steps due in the reset window now opening.

        Args:
            episode_steps: Transitions collected in the finished episode.
            num_timesteps: Model timestep count at the episode's end.
            learning_starts: Model warm-up threshold.

        Returns:
            Number of updates to run before the physical reset.
        """
        if self.unit is TrainFrequencyUnit.STEP:
            # Completed rounds were accrued per transition; a partial round
            # keeps counting into the next episode, as SB3's collector does.
            due, self._pending_updates = self._pending_updates, 0
            return due
        self._rollout_steps += episode_steps
        self._rollout_episodes += 1
        if self._rollout_episodes < self.frequency:
            return 0
        due = self._round_updates(
            self._rollout_steps,
            num_timesteps=num_timesteps,
            learning_starts=learning_starts,
        )
        self._rollout_steps = 0
        self._rollout_episodes = 0
        return due


class SACEpisodeTrainingStrategy:
    """Store SAC transitions continuously and train during physical resets.

    One model-owned replay buffer is used for the complete process, so samples
    from earlier FlowGames episodes remain available to later updates; the
    launcher persists it next to the model archive (SB3's own archive
    excludes replay data). Any SB3 ``train_freq`` is honored through a
    :class:`ResetWindowSchedule`: the updates SB3 would interleave with
    collection run in the reset window instead, so the physical loop is
    never paused.
    """

    tb_log_name = "SAC"

    def __init__(self, model: SAC, *, log_interval: int = 4) -> None:
        """Attach a SAC model and derive its reset-window schedule.

        Args:
            model: Initialized SAC model attached to the shared environment.
            log_interval: Episodes between SB3 log dumps.

        Raises:
            ValueError: If ``train_freq`` has a non-positive frequency.
        """
        model._convert_train_freq()
        train_freq = model.train_freq
        assert isinstance(
            train_freq, TrainFreq
        ), "SB3 must normalize train_freq before the strategy reads it."
        self.schedule = ResetWindowSchedule(
            train_freq.frequency, train_freq.unit, model.gradient_steps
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
        # The runner advanced num_timesteps before handing the transition
        # over, so step-based rounds see SB3's own warm-up boundary.
        self.schedule.on_transition(
            num_timesteps=self.model.num_timesteps,
            learning_starts=self.model.learning_starts,
        )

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
        """Run the native SAC updates the schedule makes due."""
        gradient_steps = self.schedule.on_episode_end(
            self._episode_steps,
            num_timesteps=self.model.num_timesteps,
            learning_starts=self.model.learning_starts,
        )
        if gradient_steps > 0:
            # Native SAC.train owns _n_updates, entropy updates, optimizers,
            # and target-network update scheduling.
            self.model.train(
                batch_size=self.model.batch_size,
                gradient_steps=gradient_steps,
            )


__all__ = ["ResetWindowSchedule", "SACEpisodeTrainingStrategy"]
