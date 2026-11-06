"""Dreamer agent config builder for multielementwing_control (setup_v1)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from experiments.multielementwing_control.setup_v1.configs.agents import (
    build_env_wrapper_config,
)
from experiments.multielementwing_control.setup_v1.observations import (
    WingObservations,
)


def build_dreamer_agent_config(
    *,
    active_elements: int,
    control_hz: float = 30.0,
    max_episodes: int,
    max_steps_per_episode: int,
    model_save_path: str,
    logdir: str,
    dreamer_configs: Sequence[str],
    dreamer_overrides: Mapping[str, Any] | None = None,
    model_load_path: str | None = None,
    observations: WingObservations | None = None,
) -> dict[str, Any]:
    """Build the Dreamer agent config of a multielementwing_control run.

    The action is the coordinates ``x1 y1 t1 ... tn`` of the active
    elements in [-1, 1], which the multielementwing node maps onto their
    bands; the observation is the filter bank's pose and forces of the
    active elements.

    Args:
        active_elements: Number of active elements ``n``; the action has
            ``3 n`` values and the observation ``5 n``.
        control_hz: Observation rate; polling runs three times as often.
        max_episodes: Number of training episodes.
        max_steps_per_episode: Number of steps per episode.
        model_save_path: Path where the trained model is saved.
        logdir: Directory for Dreamer training logs.
        observations: Optional policy input selection and masks.
        dreamer_configs: Dreamer config blocks merged in order.
        dreamer_overrides: Dotted Dreamer config keys applied last.
        model_load_path: Optional checkpoint of a previous run to resume
            from.

    Returns:
        The Dreamer agent config dict consumed by the agent process.
    """
    total_timesteps = max_episodes * max_steps_per_episode
    return {
        "env_wrapper_config": build_env_wrapper_config(
            active_elements, control_hz, observations
        ),
        "total_timesteps": total_timesteps,
        "verbose": 1,
        "model_save_path": model_save_path,
        "dreamer_configs": list(dreamer_configs),
        "dreamer_overrides": dict(dreamer_overrides or {}),
        "logdir": logdir,
        "steps": total_timesteps,
        # Checkpoints are saved at every episode end (latest and best),
        # never on a wall-clock timer.
        "save_every": 0,
        "model_load_path": model_load_path,
    }
