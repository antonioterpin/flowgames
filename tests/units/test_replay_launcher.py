"""Tests for the replay agent launcher's episode loop.

These exercise :func:`launch_replay_agent` end to end against a scripted
fake RPC client and a fake monotonic clock, driving the launcher through
ordinary polling gaps and explicit episode boundaries. The trajectory clock
must re-anchor only after ``episode_done``, rather than on every not-ready
response.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from experiments.replay.common.agents.replay import launch_replay_agent

_LAUNCHER = "experiments.replay.common.agents.replay.launcher"
_MOTOR_ID = "7"


# ──────────────────────────────────────────────────────────────────────────────
# Fakes / harness
# ──────────────────────────────────────────────────────────────────────────────


class _Future:
    """Minimal stand-in for a portal RPC future."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def result(self) -> Any:
        return self._value


class _FakeClient:
    """Scriptable portal.Client replacement.

    ``get_obs`` pops feedback dicts from ``feedbacks`` in order; a
    ``"_advance_to"`` key (consumed, not forwarded) sets the fake clock
    before the feedback is returned. Once the script is exhausted a
    ``run_done`` feedback is returned as a safety net so no test can spin
    forever. ``perform_action`` records the raw action dict.
    """

    def __init__(
        self,
        feedbacks: list[dict[str, Any]],
        clock: dict[str, float],
        actions: list[dict[str, Any]],
    ) -> None:
        self._feedbacks = [dict(fb) for fb in feedbacks]
        self._clock = clock
        self._actions = actions

    def get_obs(self, _agent_id: str) -> _Future:
        if self._feedbacks:
            feedback = self._feedbacks.pop(0)
        else:
            feedback = {"run_done": True}
        advance = feedback.pop("_advance_to", None)
        if advance is not None:
            self._clock["value"] = float(advance)
        return _Future(feedback)

    def perform_action(self, action_dict: dict[str, Any]) -> _Future:
        self._actions.append(action_dict)
        return _Future(None)


def _trajectory(tmp_path: Path) -> Path:
    """Short fixed-rate trajectory: values [0.0, 0.5, 1.0] at 1 Hz.

    Duration is ``(3 - 1) / 1 = 2.0`` s. ``command_at`` yields ``0.0`` at
    ``t=0`` and clamps to the last value ``1.0`` once ``t`` exceeds the end.
    """
    path = tmp_path / "traj.npz"
    np.savez(file=path, m=np.array([0.0, 0.5, 1.0]))
    return path


def _run(
    mode: str,
    trajectory_path: Path,
    feedbacks: list[dict[str, Any]],
) -> list[float]:
    """Drive the launcher with a scripted client; return the motor values.

    ``launch_replay_agent`` has exactly one return path (``return 0`` on
    ``run_done``), so its return code carries no information beyond "did
    not raise" and is deliberately not returned or asserted on; error
    paths raise and are covered by the validation tests below.
    """
    clock: dict[str, float] = {"value": 0.0}
    raw_actions: list[dict[str, Any]] = []
    fake = _FakeClient(feedbacks, clock, raw_actions)

    config: dict[str, Any] = {
        "agent_id": "replay",
        "action_topic": "/action",
        "trajectory_path": str(trajectory_path),
        "motor_names": ["m"],
        "motor_ids": [int(_MOTOR_ID)],
        "rate_hz": 1.0,
        "on_exhausted": mode,
    }
    agents_config = MagicMock()
    agents_config.env_agent_rpc_port = 5555

    with (
        patch(f"{_LAUNCHER}.portal.Client", return_value=fake),
        patch(
            f"{_LAUNCHER}.time.monotonic", side_effect=lambda: clock["value"]
        ),
        patch(f"{_LAUNCHER}.time.sleep", return_value=None),
    ):
        launch_replay_agent(config, agents_config, MagicMock())

    return [a["actions"]["/action"][_MOTOR_ID] for a in raw_actions]


# ──────────────────────────────────────────────────────────────────────────────
# Multi-episode re-anchoring
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["stop", "hold"])
def test_second_episode_replays_from_t0(mode: str, tmp_path: Path) -> None:
    """The first ready response after ``episode_done`` restarts at ``t=0``.

    Episode 1 plays two samples, the episode ends (ready -> not-ready) and
    the clock jumps far past the trajectory's end, then episode 2 begins.
    The first command of episode 2 must be the ``t=0`` command (``0.0``),
    not the clamped last value (``1.0``) nor a missing command (the process
    exiting under ``stop``).
    """
    feedbacks = [
        {"ready": True, "_advance_to": 0.0},  # ep1: t=0 -> 0.0
        {"ready": True, "_advance_to": 1.0},  # ep1: t=1 -> 0.5
        {
            "ready": False,
            "episode_done": True,
            "_advance_to": 100.0,
        },  # episode boundary
        {"ready": True},  # ep2: re-anchored -> t=0 -> 0.0
        {"run_done": True},  # exit
    ]

    values = _run(mode, _trajectory(tmp_path), feedbacks)

    assert len(values) == 3, (
        "Both episodes must be played (stop must not tear the process down "
        "at the first episode's boundary)."
    )
    assert values[0] == pytest.approx(0.0)  # ep1 t=0
    assert values[1] == pytest.approx(0.5)  # ep1 t=1
    assert values[2] == pytest.approx(
        0.0
    ), "Episode 2 must replay from t=0, not hold the clamped last value."


def test_stop_does_not_exit_when_trajectory_exhausts_mid_episode(
    tmp_path: Path,
) -> None:
    """Under ``stop`` exhaustion idles the agent without tearing it down.

    The trajectory exhausts while still ready during episode 1; the agent
    idles (emits nothing more that episode) but stays alive, then the first
    ready response after ``episode_done`` re-anchors episode 2 at ``t=0``.
    The process exits only when ``run_done`` arrives.
    """
    feedbacks = [
        {"ready": True, "_advance_to": 0.0},  # ep1: t=0 -> 0.0
        {"ready": True, "_advance_to": 5.0},  # ep1: t=5 > 2.0 exhausted -> idle
        {"ready": True},  # still ready, still exhausted -> idle
        {
            "ready": False,
            "episode_done": True,
            "_advance_to": 50.0,
        },  # episode boundary
        {"ready": True},  # ep2: re-anchored -> t=0 -> 0.0
        {"run_done": True},  # exit
    ]

    values = _run("stop", _trajectory(tmp_path), feedbacks)

    assert values == [pytest.approx(0.0), pytest.approx(0.0)], (
        "stop should emit the ep1 t=0 command, idle through exhaustion, "
        "then emit the ep2 t=0 command after re-anchoring."
    )


def test_polling_gaps_do_not_restart_until_episode_done(
    tmp_path: Path,
) -> None:
    """Only the explicit lifecycle signal resets the trajectory clock."""
    feedbacks = [
        {"ready": True, "_advance_to": 0.0},  # ep1 t=0 -> 0.0
        {"ready": False, "_advance_to": 0.25},  # ordinary polling gap
        {"ready": False, "_advance_to": 0.75},  # another polling gap
        {"ready": True, "_advance_to": 1.0},  # still ep1 t=1 -> 0.5
        {
            "ready": False,
            "episode_done": True,
            "_advance_to": 10.0,
        },
        {"ready": False, "_advance_to": 11.0},  # transition still pending
        {"ready": True, "_advance_to": 12.0},  # ep2 reset -> 0.0
        {"ready": True, "_advance_to": 13.0},  # no second reset -> 0.5
        {"run_done": True, "ready": True, "episode_done": True},
    ]

    values = _run("hold", _trajectory(tmp_path), feedbacks)

    assert values == [
        pytest.approx(0.0),
        pytest.approx(0.5),
        pytest.approx(0.0),
        pytest.approx(0.5),
    ], "Polling gaps must not re-anchor the trajectory clock mid-episode."


# ──────────────────────────────────────────────────────────────────────────────
# Single-episode regression guard (shipped default)
# ──────────────────────────────────────────────────────────────────────────────


def test_single_episode_plays_trajectory_from_t0(tmp_path: Path) -> None:
    """The shipped single-episode default replays the whole trajectory once."""
    feedbacks = [
        {"ready": True, "_advance_to": 0.0},  # t=0 -> 0.0
        {"ready": True, "_advance_to": 1.0},  # t=1 -> 0.5
        {"ready": True, "_advance_to": 2.0},  # t=2 -> 1.0 (last, not exhausted)
        {"run_done": True},  # exit
    ]

    values = _run("stop", _trajectory(tmp_path), feedbacks)

    assert values == [
        pytest.approx(0.0),
        pytest.approx(0.5),
        pytest.approx(1.0),
    ], "The single-episode default must replay the full trajectory once."


# ──────────────────────────────────────────────────────────────────────────────
# Error paths (the launcher raises; it never returns non-zero)
# ──────────────────────────────────────────────────────────────────────────────


def test_unknown_on_exhausted_mode_raises(tmp_path: Path) -> None:
    """An unrecognized ``on_exhausted`` mode is rejected before launch."""
    config: dict[str, Any] = {
        "agent_id": "replay",
        "action_topic": "/action",
        "trajectory_path": str(_trajectory(tmp_path)),
        "motor_names": ["m"],
        "motor_ids": [int(_MOTOR_ID)],
        "rate_hz": 1.0,
        "on_exhausted": "explode",
    }
    with pytest.raises(ValueError, match="'on_exhausted' must be one of"):
        launch_replay_agent(config, MagicMock(), MagicMock())


def test_motor_names_ids_length_mismatch_raises(tmp_path: Path) -> None:
    """Mismatched motor_names/motor_ids lengths are rejected before launch."""
    config: dict[str, Any] = {
        "agent_id": "replay",
        "action_topic": "/action",
        "trajectory_path": str(_trajectory(tmp_path)),
        "motor_names": ["m", "n"],
        "motor_ids": [int(_MOTOR_ID)],
        "rate_hz": 1.0,
        "on_exhausted": "stop",
    }
    with pytest.raises(ValueError, match="'motor_names' length"):
        launch_replay_agent(config, MagicMock(), MagicMock())
