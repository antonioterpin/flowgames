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

from experiments.replay.shared.agents.replay import launch_replay_agent
from experiments.replay.shared.agents.replay.launcher import ReplayPolicy
from tests.support.fake_portal import FakePortalClient

_LAUNCHER = "experiments.replay.shared.agents.replay.launcher"
_MOTOR_ID = "7"


# ──────────────────────────────────────────────────────────────────────────────
# Harness
# ──────────────────────────────────────────────────────────────────────────────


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
    # The run_done exhaustion feedback is a safety net so no test can spin
    # forever if its script under-counts the launcher's polls.
    fake = FakePortalClient(
        feedbacks, clock=clock, exhausted_feedback={"run_done": True}
    )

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

    return [a["actions"]["/action"][_MOTOR_ID] for a in fake.actions]


# ──────────────────────────────────────────────────────────────────────────────
# Multi-episode re-anchoring
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["stop", "hold", "loop"])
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
    assert values[0] == pytest.approx(
        0.0
    ), f"Episode 2 must replay from t=0, got {values[0]}"
    assert values[1] == pytest.approx(
        0.5
    ), f"Episode 2 must advance to t=1, got {values[1]}"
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


def test_loop_re_anchors_at_the_moment_of_exhaustion(tmp_path: Path) -> None:
    """Under ``loop`` exhaustion restarts the trajectory in place.

    The clock is re-anchored to the instant exhaustion is detected, so
    playback resumes at ``t=0`` and advances from there -- one second
    later must give the second sample, not ``hold``'s clamped last value
    nor ``stop``'s silence.
    """
    feedbacks = [
        {"ready": True, "_advance_to": 0.0},  # t=0 -> 0.0
        {"ready": True, "_advance_to": 5.0},  # t=5 > 2.0 exhausted -> loop
        {"ready": True, "_advance_to": 6.0},  # 1 s after re-anchor -> 0.5
        {"run_done": True},  # exit
    ]

    values = _run("loop", _trajectory(tmp_path), feedbacks)

    assert values == [
        pytest.approx(0.0),
        pytest.approx(0.0),
        pytest.approx(0.5),
    ], (
        "loop must restart at t=0 on exhaustion and keep advancing from "
        f"the new anchor, got {values}"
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


@pytest.mark.parametrize("dimensions", [1, 3])
def test_inline_replay_supports_vector_actions_and_step_timing(
    dimensions: int,
) -> None:
    """Observation steps determine phase changes even when delivery is slow."""
    names = [f"control_{i}" for i in range(dimensions)]
    values = [(i + 1) / dimensions for i in range(dimensions)]
    policy = ReplayPolicy(
        {
            "motor_names": names,
            "action_topic": "/controls",
            "action_format": "vector",
            "clock": "steps",
            "on_exhausted": "hold",
            "events": {
                name: [(0, value), (2, 0.0)]
                for name, value in zip(names, values, strict=True)
            },
        }
    )
    for step, elapsed in [(0, 0.0), (1, 30.0)]:
        action = policy(step, elapsed)
        assert action is not None, "Replay must produce an action"
        np.testing.assert_allclose(action["/controls"], values)
    action = policy(2, 40.0)
    assert action is not None, "The final neutral action is held"
    np.testing.assert_allclose(action["/controls"], np.zeros(dimensions))
    restarted = policy(0, 0.0)
    assert restarted is not None, "A new episode restarts the trajectory"
    np.testing.assert_allclose(restarted["/controls"], values)


def test_ready_episode_boundary_restarts_without_losing_first_command(
    tmp_path: Path,
) -> None:
    """A ready response may also mark an episode boundary."""
    values = _run(
        "hold",
        _trajectory(tmp_path),
        [
            {"ready": True, "_advance_to": 0.0},
            {"ready": True, "_advance_to": 1.0},
            {"ready": True, "episode_done": True, "_advance_to": 20.0},
            {"ready": True, "_advance_to": 21.0},
            {"run_done": True},
        ],
    )
    assert values == [
        0.0,
        0.5,
        0.0,
        0.5,
    ], "Each episode must start at its first command"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.01])
def test_inline_replay_rejects_invalid_actions(value: float) -> None:
    """Inline events receive the same range checks as trajectory files."""
    with pytest.raises(ValueError, match="finite and in"):
        ReplayPolicy(
            {
                "motor_names": ["control"],
                "action_topic": "/controls",
                "action_format": "vector",
                "events": {"control": [(0, value)]},
            }
        )


def test_explicit_replay_budget_finishes_the_run(tmp_path: Path) -> None:
    """A bounded replay acknowledges shutdown instead of abandoning the env."""
    fake = FakePortalClient(
        [
            {"ready": True},
            {"episode_done": True},
            {"run_done": True},
        ]
    )
    client = MagicMock(wraps=fake)
    client.finish_run = MagicMock()
    agents = MagicMock()
    agents.env_agent_rpc_port = 5555
    config = {
        "agent_id": "replay",
        "action_topic": "/action",
        "trajectory_path": str(_trajectory(tmp_path)),
        "motor_names": ["m"],
        "motor_ids": [7],
        "rate_hz": 1.0,
        "episodes": 1,
    }
    with patch(f"{_LAUNCHER}.portal.Client", return_value=client):
        launch_replay_agent(config, agents, MagicMock())
    client.finish_run.assert_called_once()
    client.close.assert_called_once()
    assert len(fake.actions) == 1, "No extra episode is started"
