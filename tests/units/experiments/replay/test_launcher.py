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

from experiments.shared.agents.replay import launch_replay_agent
from experiments.shared.agents.replay.launcher import ReplayPolicy
from tests.support.fake_portal import FakePortalClient

_LAUNCHER = "experiments.shared.agents.replay.launcher"
_MOTOR_ID = "7"
_CLIENT = "flowgames.environment.wrappers.base_wrapper.portal.Client"


def _feedbacks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Complete scripted RPC deliveries with the environment's fields."""
    return [
        {
            "ready": False,
            "observation": {},
            "reward": 0.0,
            "complete": True,
            **record,
        }
        for record in records
    ]


def _runtime_configs() -> tuple[Any, Any]:
    agents, network = MagicMock(), MagicMock()
    agents.env_agent_rpc_port = 5555
    agents.agents["replay"].phase_clock_hz = None
    network.get_node_by_name.return_value.host = "127.0.0.1"
    return agents, network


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
        _feedbacks(feedbacks),
        clock=clock,
        exhausted_feedback=_feedbacks([{"run_done": True}])[0],
    )

    config: dict[str, Any] = {
        "agent_id": "replay",
        "env_node_name": "env",
        "action_topic": "/action",
        "trajectory_path": str(trajectory_path),
        "motor_names": ["m"],
        "motor_ids": [int(_MOTOR_ID)],
        "rate_hz": 1.0,
        "on_exhausted": mode,
    }
    agents_config, network_config = _runtime_configs()

    with (
        patch(_CLIENT, return_value=fake),
        patch(
            f"{_LAUNCHER}.time.monotonic", side_effect=lambda: clock["value"]
        ),
        patch(f"{_LAUNCHER}.time.sleep", return_value=None),
    ):
        launch_replay_agent(config, agents_config, network_config)

    return [a["actions"]["/action"][_MOTOR_ID] for a in fake.actions]


def test_folder_plays_the_next_file_each_episode(tmp_path: Path) -> None:
    """A folder of trajectories replays a recorded run episode by episode.

    Each episode starts the next file (by name) from ``t=0``; after the
    last file the folder starts again from the first.
    """
    for i, value in enumerate([0.1, 0.2]):
        np.savez(file=tmp_path / f"ep{i:03d}.npz", m=np.array([value, -value]))
    policy = ReplayPolicy(
        {
            "action_topic": "/action",
            "trajectory_path": str(tmp_path),
            "motor_names": ["m"],
            "motor_ids": [int(_MOTOR_ID)],
            "rate_hz": 1.0,
            "on_exhausted": "hold",
        }
    )
    played = []
    for _ in range(3):
        for step, elapsed in enumerate([0.0, 1.0]):
            actions = policy(step, elapsed)
            assert actions is not None, "Replay holds after a file ends"
            played.append(float(actions["/action"][0]))
    assert played == pytest.approx(
        [0.1, -0.1, 0.2, -0.2, 0.1, -0.1]
    ), "Episode N plays file N from its start, wrapping after the last"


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
        {"ready": True, "complete": False, "_advance_to": 0.75},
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
        "env_node_name": "env",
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
        "env_node_name": "env",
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
def test_inline_vector_replay_uses_the_existing_rpc_loop(
    dimensions: int,
) -> None:
    """Configured controls repeat through the same episode boundaries."""
    names = [f"control_{i}" for i in range(dimensions)]
    fake = FakePortalClient(
        _feedbacks(
            [
                {"ready": True},
                {"ready": True},
                {"episode_done": True},
                {"ready": True},
                {"run_done": True},
            ]
        ),
        exhausted_feedback=_feedbacks([{"run_done": True}])[0],
    )
    config = {
        "agent_id": "replay",
        "env_node_name": "env",
        "action_topic": "/controls",
        "motor_names": names,
        "action_format": "vector",
        "clock": "steps",
        "on_exhausted": "hold",
        "events": {name: [(0, 0.25), (1, -0.5)] for name in names},
    }
    agents, network = _runtime_configs()
    with patch(_CLIENT, return_value=fake):
        launch_replay_agent(config, agents, network)
    np.testing.assert_allclose(
        [action["actions"]["/controls"] for action in fake.actions],
        [[0.25] * dimensions, [-0.5] * dimensions, [0.25] * dimensions],
    )
    assert fake.closed, "Release the RPC connection at run completion"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 1.1])
def test_invalid_inline_controls_are_rejected(value: float) -> None:
    """Reject invalid commands before opening the RPC connection."""
    with pytest.raises(ValueError, match="finite and in"):
        ReplayPolicy(
            {
                "motor_names": ["control"],
                "action_topic": "/controls",
                "action_format": "vector",
                "events": {"control": [(0, value)]},
            }
        )


@pytest.mark.parametrize("source", ["inline", "file"])
def test_single_command_is_sent_before_replay_exhaustion(
    tmp_path: Path, source: str
) -> None:
    """Startup latency cannot skip a trajectory's only command."""
    fake = FakePortalClient(
        _feedbacks([{"ready": True}, {"run_done": True}]),
        exhausted_feedback=_feedbacks([{"run_done": True}])[0],
    )
    config: dict[str, Any] = {
        "agent_id": "replay",
        "env_node_name": "env",
        "action_topic": "/controls",
        "motor_names": ["joint"],
        "action_format": "vector",
    }
    if source == "inline":
        config["events"] = {"joint": [(0.0, 0.25)]}
    else:
        path = tmp_path / "single.npz"
        np.savez(path, joint=np.array([0.25]))
        config.update(trajectory_path=str(path), rate_hz=30.0)
    agents, network = _runtime_configs()
    with (
        patch(_CLIENT, return_value=fake),
        patch(f"{_LAUNCHER}.time.monotonic", side_effect=[0.0, 0.001]),
    ):
        launch_replay_agent(config, agents, network)

    assert len(fake.actions) == 1, "Send the initial command before stopping"
    np.testing.assert_allclose(fake.actions[0]["actions"]["/controls"], [0.25])
