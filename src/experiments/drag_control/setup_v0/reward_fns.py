"""Reward function registry for drag_control (setup_v0)."""

from collections.abc import Callable

from experiments.drag_control.common.reward_fns import build_reward_fns
from experiments.drag_control.setup_v0.build_config import TORQUE_REFERENCE_KEY
from experiments.drag_control.setup_v0.configs.network import Topics

reward_fns: dict[str, Callable[..., float]] = build_reward_fns(
    torque_topic=Topics.TORQUE_FILTERED,
    reference_key=TORQUE_REFERENCE_KEY,
)
