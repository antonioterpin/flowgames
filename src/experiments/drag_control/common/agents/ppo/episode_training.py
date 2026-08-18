"""Episode-aligned PPO collection and reset-window optimization."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import goggles as gg
import gymnasium
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import obs_as_tensor
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnvObs,
    VecEnvStepReturn,
)

from flowgames.environment.wrappers.base_wrapper import FlowGamesRunDoneError

logger = gg.get_logger(
    "flowgames.experiments.drag_control.ppo_episode_training",
    scope="flowgames.experiments.drag_control.ppo_episode_training",
)


class DeferredResetDummyVecEnv(DummyVecEnv):
    """Single-environment VecEnv that returns terminal steps before reset.

    Stable-Baselines3's normal ``DummyVecEnv`` resets inside ``step_wait``.
    Deferring that reset lets PPO optimize while FlowGames performs its
    already-asynchronous physical reset.
    """

    def __init__(self, env: gymnasium.Env) -> None:
        """Wrap one monitored Gymnasium environment.

        Args:
            env: The drag-control environment to vectorize.
        """
        super().__init__([lambda: Monitor(env)])
        self._needs_reset = False

    def step_wait(self) -> VecEnvStepReturn:
        """Take one step without automatically resetting after termination.

        Returns:
            SB3's vectorized observation, reward, done, and info tuple.

        Raises:
            RuntimeError: If called again after a terminal step without reset.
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
        """Reset while preserving parent VecEnv bookkeeping."""
        obs = super().reset()
        self._needs_reset = False
        return obs


@dataclass(frozen=True)
class _EpisodeRecord:
    """One transition in the format consumed by ``RolloutBuffer.add``."""

    observation: np.ndarray
    action: np.ndarray
    reward: np.ndarray
    episode_start: np.ndarray
    value: torch.Tensor
    log_prob: torch.Tensor


def _collect_physical_episode(
    model: PPO,
    env: DeferredResetDummyVecEnv,
    callback: BaseCallback,
) -> tuple[list[_EpisodeRecord], bool]:
    """Collect one physical episode using SB3 policy inference.

    Args:
        model: Initialized PPO model.
        env: Deferred-reset one-environment VecEnv.
        callback: Initialized SB3 callback.

    Returns:
        The episode records and whether callback-driven training should
        continue.
    """
    assert (
        model._last_obs is not None
    ), "PPO learning must initialize observations."
    assert (
        model._last_episode_starts is not None
    ), "PPO learning must initialize episode-start markers."
    model.policy.set_training_mode(False)
    callback.on_rollout_start()
    records: list[_EpisodeRecord] = []
    dones = np.zeros(env.num_envs, dtype=bool)
    n_steps = 0
    if model.use_sde:
        model.policy.reset_noise(env.num_envs)

    while not bool(dones[0]):
        if (
            model.use_sde
            and model.sde_sample_freq > 0
            and n_steps % model.sde_sample_freq == 0
        ):
            model.policy.reset_noise(env.num_envs)
        old_obs = model._last_obs
        assert (
            old_obs is not None
        ), "PPO must have an observation before collecting."
        episode_starts = model._last_episode_starts
        with torch.no_grad():
            obs_tensor = obs_as_tensor(old_obs, model.device)
            actions, values, log_probs = model.policy(obs_tensor)
        actions = actions.cpu().numpy()
        clipped_actions = actions
        if isinstance(model.action_space, gymnasium.spaces.Box):
            if model.policy.squash_output:
                clipped_actions = model.policy.unscale_action(clipped_actions)
            else:
                clipped_actions = np.clip(
                    actions,
                    model.action_space.low,
                    model.action_space.high,
                )

        new_obs, rewards, dones, infos = env.step(clipped_actions)
        model.num_timesteps += env.num_envs
        callback.update_locals(locals())
        if not callback.on_step():
            return records, False
        model._update_info_buffer(infos, dones)
        n_steps += 1

        # Match SB3's time-limit bootstrap behavior. FlowGames currently ends
        # physical episodes as terminated, but the VecEnv remains compatible
        # with a future or synthetic truncated episode.
        if (
            dones[0]
            and infos[0].get("terminal_observation") is not None
            and infos[0].get("TimeLimit.truncated", False)
        ):
            terminal_obs = model.policy.obs_to_tensor(
                infos[0]["terminal_observation"]
            )[0]
            with torch.no_grad():
                terminal_value = model.policy.predict_values(terminal_obs)[0]
            rewards[0] += model.gamma * terminal_value

        # Keep SB3's callback-before-buffer ordering.
        records.append(
            _EpisodeRecord(
                observation=np.array(old_obs, copy=True),
                action=np.array(actions, copy=True),
                reward=np.array(rewards, copy=True),
                episode_start=np.array(episode_starts, copy=True),
                value=values.detach().clone(),
                log_prob=log_probs.detach().clone(),
            )
        )
        model._last_obs = new_obs  # type: ignore[assignment]
        model._last_episode_starts = dones

    return records, True


def _build_episode_rollout_buffer(
    model: PPO, records: list[_EpisodeRecord]
) -> RolloutBuffer:
    """Build and terminal-finalize an exact-size SB3 rollout buffer.

    Args:
        model: PPO model supplying spaces and GAE parameters.
        records: Every valid transition from one physical episode.

    Returns:
        A full rollout buffer ready for ``PPO.train``.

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
    assert (
        buffer.full
    ), "Exact-size episode buffer must be full after insertion."
    buffer.compute_returns_and_advantage(
        last_values=records[-1].value.new_zeros(model.n_envs),
        dones=np.ones(model.n_envs, dtype=bool),
    )
    return buffer


def learn_during_resets(
    model: PPO,
    env: DeferredResetDummyVecEnv,
    *,
    total_timesteps: int,
    callback: BaseCallback,
) -> None:
    """Train once per physical episode while its successor is resetting.

    Args:
        model: Fresh or loaded PPO model using ``env``.
        env: Deferred-reset environment attached to ``model``.
        total_timesteps: Schedule horizon for this run.
        callback: Persistence and lifecycle callback.
    """
    total_timesteps, callback = model._setup_learn(
        total_timesteps=total_timesteps,
        callback=callback,
        reset_num_timesteps=True,
        tb_log_name="PPO",
        progress_bar=False,
    )
    callback.on_training_start(locals(), globals())
    iteration = 0
    try:
        while True:
            records, continue_training = _collect_physical_episode(
                model, env, callback
            )
            if not continue_training:
                break

            # PPO training assumes each physical episode contains at least two
            # transitions.
            if len(records) < 2:
                logger.warning(
                    "Skipping PPO update for pathological episode with "
                    f"{len(records)} transition(s)."
                )
            else:
                model.rollout_buffer = _build_episode_rollout_buffer(
                    model, records
                )
                callback.on_rollout_end()
                model._update_current_progress_remaining(
                    model.num_timesteps,
                    total_timesteps,
                )
                iteration += 1
                model.train()
                model.dump_logs(iteration)

            try:
                model._last_obs = env.reset()  # type: ignore[assignment]
            except FlowGamesRunDoneError:
                break
            model._last_episode_starts = np.ones(env.num_envs, dtype=bool)
    finally:
        callback.on_training_end()


__all__ = ["DeferredResetDummyVecEnv", "learn_during_resets"]
