"""Unit tests for the replay tracking reward.

The reward scores how closely the replayed actuator feedback tracks the
expected per-step command sequence. An ideal sim tracker returns the applied
command as feedback, so a faithful replay scores ~0; any deviation (wrong
motor mapping, scaling, or timing) drives it negative. State is duck-typed
(the reward only reads ``agents[id].n_steps`` and ``latest_measurements``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from experiments.shared.rewards import make_replay_tracking_reward
from flowgames.environment.state import (
    AgentState,
    FlowGamesEnvironmentState,
)

_TOPIC = "/myactuator/feedback"
_AGENT = "replay"
_SCALE = 1000.0
# 3 steps, 2 motors, normalized commands in [-1, 1].
_EXPECTED = np.array([[0.3, -0.5], [0.4, -0.6], [0.2, 0.1]])


def _state(n_steps: int, feedback: Any) -> FlowGamesEnvironmentState:
    """Environment state exposing what the reward reads.

    Args:
        n_steps: Number of steps the agent has taken; selects the expected
            command frame the reward compares against.
        feedback: Latest actuator feedback array published on ``_TOPIC``.

    Returns:
        A real ``FlowGamesEnvironmentState`` with the agent's step count
        and the latest feedback measurement set.
    """
    return FlowGamesEnvironmentState(
        agents={_AGENT: AgentState(n_steps=n_steps)},
        latest_measurements={_TOPIC: feedback},
    )


def _reward() -> Any:
    """Build the replay tracking reward over the module-level fixtures.

    Returns:
        The reward callable produced by ``make_replay_tracking_reward`` for
        ``_EXPECTED`` on ``_TOPIC``/``_AGENT`` at ``_SCALE``.
    """
    return make_replay_tracking_reward(
        _EXPECTED, feedback_topic=_TOPIC, agent_id=_AGENT, scale=_SCALE
    )


def test_perfect_replay_scores_zero() -> None:
    """Feedback equal to the expected command (scaled) scores 0 every step."""
    reward = _reward()
    for k in range(len(_EXPECTED)):
        assert reward(_state(k, _EXPECTED[k] * _SCALE)) == pytest.approx(
            0.0
        ), "An exact match must incur zero penalty."


def test_mismatch_scores_negative_by_the_error() -> None:
    """A per-motor asymmetric error scores the mean absolute deviation.

    Offsets differ per motor (+0.1 on motor 0, -0.3 on motor 1) so a
    reward that only scored a single motor would not reproduce the -0.2
    mean; this pins that every motor channel is compared.
    """
    reward = _reward()
    off = (_EXPECTED[0] + np.array([0.1, -0.3])) * _SCALE
    # mean(|+0.1|, |-0.3|) = 0.2
    assert reward(_state(0, off)) == pytest.approx(
        -0.2
    ), "The penalty must sum each motor's absolute error."


def test_agent_absent_defaults_to_step_zero_frame() -> None:
    """With the agent missing from state, the reward scores against frame 0.

    ``state.agents.get(agent_id)`` returns None (e.g. the very first call,
    before any step is recorded), so ``step`` defaults to 0: frame-0
    feedback scores 0, and frame-1 feedback is scored against frame 0.
    """
    reward = _reward()
    absent_at_frame0 = FlowGamesEnvironmentState(
        agents={},
        latest_measurements={_TOPIC: _EXPECTED[0] * _SCALE},
    )
    assert reward(absent_at_frame0) == pytest.approx(
        0.0
    ), "Without the agent the reward must score against frame 0."

    # Frame-1 feedback is still compared against frame 0 (step defaulted to
    # 0), proving the None-agent branch does not advance the index.
    absent_at_frame1 = FlowGamesEnvironmentState(
        agents={},
        latest_measurements={_TOPIC: _EXPECTED[1] * _SCALE},
    )
    # mean(|0.4-0.3|, |-0.6-(-0.5)|) = mean(0.1, 0.1) = 0.1
    assert reward(absent_at_frame1) == pytest.approx(
        -0.1
    ), "The None-agent branch must not advance the frame index."


def test_step_index_past_end_clamps_to_last_frame() -> None:
    """Steps beyond the trajectory reuse the last expected frame."""
    reward = _reward()
    assert reward(_state(99, _EXPECTED[-1] * _SCALE)) == pytest.approx(
        0.0
    ), "Past the trajectory end the last frame must be the target."


def test_wrong_feedback_width_is_neutral() -> None:
    """Mismatched feedback width returns 0 (cannot score)."""
    reward = _reward()
    assert (
        reward(_state(0, np.array([0.3]) * _SCALE)) == 0.0
    ), "Without an agent there must be no tracking penalty."
