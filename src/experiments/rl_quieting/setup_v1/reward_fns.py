"""Reward function registry for rl_quieting (setup_v1).

Unlike drag_control's fixed registry, the reward is built per run from the
``reward`` / ``region`` config, so the registry is too.
"""

from __future__ import annotations

from collections.abc import Callable

from experiments.rl_quieting.setup_v1.build_config import (
    REWARD_FN_NAME,
    REWARD_REFERENCE_KEY,
)
from experiments.rl_quieting.setup_v1.configs.agents import Agents
from experiments.rl_quieting.shared.flow_rewards import (
    FlowReward,
    FlowRewardSpec,
)

__all__ = ["build_reward_fns"]


def build_reward_fns(
    spec: FlowRewardSpec, *, flow_topic: str
) -> dict[str, Callable[..., float]]:
    """The run's reward registry: the configured flow reward.

    Args:
        spec: What the reward scores.
        flow_topic: The flow topic the reward reads.

    Returns:
        ``{REWARD_FN_NAME: reward}``.
    """
    return {
        REWARD_FN_NAME: FlowReward(
            spec,
            flow_topic=flow_topic,
            agent_id=Agents.AGENT_0,
            reference_key=REWARD_REFERENCE_KEY,
        )
    }
