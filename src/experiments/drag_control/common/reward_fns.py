"""Shared reward function registry factory for drag_control experiments.

Both setup_v0 and setup_v1 expose exactly two modes--``drag_reduction``
and ``drag_increase``--bound to
:func:`experiments.shared.rewards.reward_drag_reduction` and
:func:`experiments.shared.rewards.reward_drag_increase` with a
setup-specific torque topic and reference key.
"""

from __future__ import annotations

import functools
from functools import partial

from experiments.shared.rewards import (
    reward_drag_increase,
    reward_drag_reduction,
)

__all__ = ["build_reward_fns"]


def build_reward_fns(
    *,
    torque_topic: str,
    reference_key: str,
) -> dict[str, partial[float]]:
    """Return the ``drag_reduction`` / ``drag_increase`` reward registry.

    Args:
        torque_topic: Torque topic to read inside each reward function.
        reference_key: Env-state key holding the baseline torque.

    Returns:
        Registry mapping ``"drag_reduction"`` / ``"drag_increase"`` to
        the corresponding pre-bound reward partial.
    """
    return {
        "drag_reduction": functools.partial(
            reward_drag_reduction,
            torque_topic=torque_topic,
            reference_key=reference_key,
        ),
        "drag_increase": functools.partial(
            reward_drag_increase,
            torque_topic=torque_topic,
            reference_key=reference_key,
        ),
    }
