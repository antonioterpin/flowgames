"""Algorithm-independent physical-episode lifecycle for SB3 agents."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Protocol

import gymnasium
import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnvObs,
    VecEnvStepReturn,
)

from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError


class DeferredResetDummyVecEnv(DummyVecEnv):
    """Single-environment VecEnv that exposes terminal steps before reset.

    Unlike ``DummyVecEnv``, a terminal step does not implicitly call the
    physical environment's reset. Callers must explicitly reset after their
    between-episode work finishes.
    """

    def __init__(self, env: gymnasium.Env) -> None:
        """Wrap one monitored physical environment.

        Args:
            env: Gymnasium environment representing the physical facility.
        """
        super().__init__([lambda: Monitor(env)])
        self._needs_reset = False

    def step_wait(self) -> VecEnvStepReturn:
        """Step once without DummyVecEnv's automatic terminal reset.

        Returns:
            Vectorized observation, reward, done, and info values.

        Raises:
            RuntimeError: If called after termination and before reset.
        """
        if self._needs_reset:
            raise RuntimeError(
                "Terminal environment must be reset before step()."
            )

        obs, reward, terminated, truncated, info = self.envs[0].step(
            self.actions[0]
        )
        done = terminated or truncated
        info = dict(info)
        info["TimeLimit.truncated"] = truncated and not terminated
        if done:
            info["terminal_observation"] = obs
            self._needs_reset = True

        self.buf_rews[0] = reward
        self.buf_dones[0] = done
        self.buf_infos[0] = info
        self._save_obs(0, obs)
        return (
            self._obs_from_buf(),
            np.copy(self.buf_rews),
            np.copy(self.buf_dones),
            deepcopy(self.buf_infos),
        )

    def reset(self) -> VecEnvObs:
        """Reset explicitly after between-episode work has completed.

        Returns:
            Initial vectorized observation for the next physical episode.
        """
        obs = super().reset()
        self._needs_reset = False
        return obs


class EpisodeTrainingStrategy(Protocol):
    """Algorithm-specific collection and reset-window training adapter."""

    tb_log_name: str

    @property
    def model(self) -> BaseAlgorithm:
        """Return the SB3 model whose common lifecycle the runner manages."""
        ...

    def begin_episode(self) -> None:
        """Prepare algorithm-specific state for a physical episode."""
        ...

    def select_action(
        self, observation: VecEnvObs
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Select an environment action and expose callback locals.

        Args:
            observation: Current vectorized observation.

        Returns:
            Environment action and algorithm collection locals expected by
            the configured SB3 callback.
        """
        ...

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
        """Consume one completed environment transition.

        Args:
            observation: Observation used to select the action.
            next_observation: Observation returned by the environment.
            rewards: Vectorized rewards returned by the environment.
            dones: Vectorized terminal flags.
            infos: Per-environment transition metadata.
            episode_starts: SB3 episode-start markers for ``observation``.
        """
        ...

    def finalize_episode(self, episode_steps: int) -> bool:
        """Finalize collected data before the rollout-end callback.

        Args:
            episode_steps: Transitions collected in the physical episode.

        Returns:
            Whether finalization succeeded and training should run.
        """
        ...

    def finish_episode(self) -> None:
        """Train after rollout finalization and its callback.

        Side Effects:
            May update the model and emit algorithm-specific logs.
        """
        ...


def learn_during_resets(
    strategy: EpisodeTrainingStrategy,
    env: DeferredResetDummyVecEnv,
    *,
    total_timesteps: int,
    callback: BaseCallback,
    reset_num_timesteps: bool = True,
) -> None:
    """Run complete physical episodes and optimize before explicit reset.

    Args:
        strategy: Algorithm adapter for action collection and training.
        env: Single deferred-reset vector environment attached to the model.
        total_timesteps: SB3 schedule horizon for the learning run.
        callback: Initialized through SB3 and notified during collection.
        reset_num_timesteps: SB3's resume switch. ``False`` continues the
            loaded model's timestep, episode, and update counters (the
            budget is added on top), so warm-up thresholds such as
            ``learning_starts`` see the run being resumed.

    Raises:
        ValueError: If ``env`` does not contain exactly one environment.

    Side Effects:
        Updates the strategy model, invokes callbacks, and explicitly resets
        the physical environment only after between-episode training.
    """
    if env.num_envs != 1:
        raise ValueError("Physical-episode training requires exactly one env.")

    model = strategy.model
    total_timesteps, callback = model._setup_learn(
        total_timesteps=total_timesteps,
        callback=callback,
        reset_num_timesteps=reset_num_timesteps,
        tb_log_name=strategy.tb_log_name,
        progress_bar=False,
    )
    callback.on_training_start(locals(), globals())
    try:
        while model.num_timesteps < total_timesteps:
            assert (
                model._last_obs is not None
            ), "SB3 learning setup must initialize the last observation."
            assert (
                model._last_episode_starts is not None
            ), "SB3 learning setup must initialize episode-start markers."
            strategy.begin_episode()
            callback.on_rollout_start()
            n_steps = 0
            continue_training = True
            dones = np.zeros(env.num_envs, dtype=bool)

            while not bool(dones[0]):
                old_obs = model._last_obs
                episode_starts = model._last_episode_starts
                assert (
                    old_obs is not None
                ), "Every physical step requires a previous observation."
                assert (
                    episode_starts is not None
                ), "Every physical step requires episode-start markers."
                clipped_actions, algorithm_locals = strategy.select_action(
                    old_obs
                )
                actions = algorithm_locals["actions"]
                new_obs, rewards, dones, infos = env.step(clipped_actions)
                model.num_timesteps += env.num_envs

                callback_locals = locals()
                callback_locals.update(algorithm_locals)
                callback.update_locals(callback_locals)
                if not callback.on_step():
                    continue_training = False
                    break
                model._update_info_buffer(infos, dones)
                n_steps += 1
                strategy.record_transition(
                    old_obs,
                    next_observation=new_obs,
                    rewards=rewards,
                    dones=dones,
                    infos=infos,
                    episode_starts=episode_starts,
                )
                model._last_obs = new_obs  # type: ignore[assignment]
                model._last_episode_starts = dones

            if not continue_training:
                break
            if strategy.finalize_episode(n_steps):
                callback.on_rollout_end()
                model._update_current_progress_remaining(
                    model.num_timesteps, total_timesteps
                )
                strategy.finish_episode()

            try:
                reset_observation = env.reset()
            except FlowGamesRunDoneError:
                break
            model._last_obs = reset_observation  # type: ignore[assignment]
            model._last_episode_starts = np.ones(env.num_envs, dtype=bool)
    finally:
        callback.on_training_end()
