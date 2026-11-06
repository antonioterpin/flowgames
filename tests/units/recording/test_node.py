"""Recording deadlines, lifecycle order, startup policy, and shutdown."""

import threading
from collections.abc import Iterator
from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest

from flowgames.component import ComponentNode
from flowgames.recording.config import RecordingConfig
from flowgames.recording.node import RecordingNode


@pytest.fixture
def node(monkeypatch: pytest.MonkeyPatch) -> Iterator[RecordingNode]:
    """A recording node with lifecycle transport and storage observed."""
    monkeypatch.setattr(ComponentNode, "__init__", lambda *a, **kw: None)
    monkeypatch.setattr("flowgames.component.start_episode_logging", Mock())
    monkeypatch.setattr("flowgames.component.stop_episode_logging", Mock())
    recorder = Mock()
    result = RecordingNode(
        name="network_camera",
        command_topic="camera.command",
        info_topic="info",
        first_episode_number=7,
        config=RecordingConfig(capture_at_s=30),
        network_config=Mock(),
        recorder=recorder,
    )
    result.ready = Mock()
    yield result
    result.stop()


@pytest.mark.parametrize(
    ("received_at", "expected"), [(99.9, 0), (129.9, 0), (130.0, 1), (130.1, 1)]
)
def test_snapshot_uses_reception_deadline_once(
    node: RecordingNode,
    monkeypatch: pytest.MonkeyPatch,
    received_at: float,
    expected: int,
) -> None:
    """Delayed processing never qualifies a frame from before the deadline."""
    logged = Mock()
    monkeypatch.setattr("flowgames.recording.node.log_payload", logged)
    node.on_cmd(
        {"command": "start_episode", "data": {"episode_start_time": 100.0}}
    )
    frame = np.full((4, 4), 7, np.uint8)
    for _ in range(2):
        node.capture(frame, received_at=received_at)
    assert logged.call_count == expected, "Capture each eligible episode once"
    if expected:
        assert (
            logged.call_args.kwargs["prefix"] == "network_camera/0007"
        ), "Name by episode"
        np.testing.assert_array_equal(logged.call_args.kwargs["value"], frame)


def test_episode_transition_rejects_old_frames(
    node: RecordingNode, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Frames outside an active episode never create an artifact."""
    logged = Mock()
    monkeypatch.setattr("flowgames.recording.node.log_payload", logged)
    frame = np.zeros((4, 4), np.uint8)
    node.capture(frame, received_at=130)
    node.on_cmd(
        {"command": "start_episode", "data": {"episode_start_time": 100.0}}
    )
    node.on_cmd({"command": "stop_episode"})
    node.capture(frame, received_at=150)
    node.on_cmd(
        {"command": "start_episode", "data": {"episode_start_time": 200.0}}
    )
    node.capture(frame, received_at=150)
    node.capture(frame, received_at=230)
    assert (
        logged.call_count == 1
    ), "Only the new episode's fresh frame qualifies"
    assert (
        logged.call_args.kwargs["prefix"] == "network_camera/0008"
    ), "Advance the artifact name"


def test_recording_boundary_precedes_ready(node: RecordingNode) -> None:
    """The environment cannot start an episode before its recorder is marked."""
    events = []
    cast(Mock, node.recorder).start_episode.side_effect = (
        lambda n: events.append(("start", n))
    )
    cast(Mock, node.recorder).stop_episode.side_effect = lambda: events.append(
        ("stop", node.episode_number)
    )
    cast(Mock, node.ready).side_effect = lambda: events.append(
        ("ready", node.episode_number)
    )
    node.on_cmd(
        {"command": "start_episode", "data": {"episode_start_time": 100.0}}
    )
    node.on_cmd({"command": "stop_episode"})
    assert events == [
        ("start", 7),
        ("ready", 7),
        ("stop", 7),
        ("ready", 8),
    ], "Acknowledge only after marking the boundary"


@pytest.mark.parametrize("required", [True, False])
def test_startup_policy_handles_unavailable_input(
    node: RecordingNode, required: bool
) -> None:
    """Only required recording makes unavailable input fatal."""
    node.config = RecordingConfig(required=required, first_frame_timeout_s=0.03)
    cast(Mock, node.recorder).grab_image.side_effect = ConnectionError(
        "offline"
    )
    if required:
        with pytest.raises(RuntimeError, match="offline"):
            node.startup(lambda: False)
    else:
        assert node.startup(lambda: False), "Optional startup may proceed"


def test_video_monitor_never_decodes_frames(node: RecordingNode) -> None:
    """Video readiness comes from packet progress, without grabbing images."""
    node.config = RecordingConfig(
        mode="video", camera_config={"video_dir": "/tmp/video"}
    )
    cast(Mock, node.recorder).poll.return_value = True
    assert node.startup(lambda: False), "Packet progress makes recording ready"
    node.stop()
    cast(Mock, node.recorder).grab_image.assert_not_called()
    assert not node._worker.is_alive(), "Shutdown must finish the monitor"


def test_startup_honors_shutdown(node: RecordingNode) -> None:
    """Shutdown interrupts the first-input barrier."""
    cast(Mock, node.recorder).grab_image.side_effect = ConnectionError(
        "offline"
    )
    assert not node.startup(
        lambda: True
    ), "Do not announce ready during shutdown"


@pytest.mark.parametrize("started", [np.asarray(100.0), np.asarray([100.0])])
def test_transport_timestamps_set_the_snapshot_deadline(
    node: RecordingNode, monkeypatch: pytest.MonkeyPatch, started
) -> None:
    """Transport scalar arrays retain the episode's capture deadline."""
    logged = Mock()
    monkeypatch.setattr("flowgames.recording.node.log_payload", logged)
    node.on_cmd(
        {"command": "start_episode", "data": {"episode_start_time": started}}
    )
    node.capture(np.zeros((4, 4), np.uint8), received_at=130)
    logged.assert_called_once()


@pytest.mark.parametrize("started", [None, float("nan"), [1, 2]])
def test_invalid_episode_timestamp_cannot_arm_capture(
    node: RecordingNode, started
) -> None:
    """Reject invalid deadlines before starting or acknowledging an episode."""
    with pytest.raises(
        ValueError, match="episode_start_time must be a finite number"
    ):
        node.on_cmd(
            {
                "command": "start_episode",
                "data": {"episode_start_time": started},
            }
        )
    cast(Mock, node.recorder).start_episode.assert_not_called()
    cast(Mock, node.ready).assert_not_called()


@pytest.mark.parametrize("required", [True, False])
def test_worker_failure_respects_required_policy(
    node: RecordingNode, required: bool
) -> None:
    """Terminal source errors fail required capture and release the source."""
    node.config = RecordingConfig(required=required)
    cast(Mock, node.recorder).grab_image.side_effect = RuntimeError(
        "source failed"
    )
    if required:
        with pytest.raises(RuntimeError, match="source failed"):
            node.startup(lambda: False)
        with pytest.raises(RuntimeError, match="source failed"):
            node.check_health()
    else:
        assert node.startup(
            lambda: False
        ), "Optional capture may be unavailable"
        node.check_health()
    node.stop()
    assert not node._worker.is_alive(), "Release a terminated worker"
    cast(Mock, node.recorder).close.assert_called()


def test_concurrent_shutdown_waits_for_clip_finalization(
    node: RecordingNode,
) -> None:
    """Concurrent shutdown callers wait for pending clip finalization."""
    node.config = RecordingConfig(
        mode="video", camera_config={"video_dir": "/tmp/video"}
    )
    cast(Mock, node.recorder).poll.return_value = True
    assert node.startup(lambda: False), "Start the video monitor"
    closing = threading.Event()
    allow_close = threading.Event()
    returned = threading.Event()

    def close():
        closing.set()
        assert allow_close.wait(3), "The test must release finalization"

    def second_stop():
        node.stop()
        returned.set()

    cast(Mock, node.recorder).close.side_effect = close
    command = threading.Thread(target=node.stop)
    launcher = threading.Thread(target=second_stop)
    command.start()
    try:
        assert closing.wait(1), "The command must begin finalizing output"
        launcher.start()
        assert not returned.wait(
            0.05
        ), "The launcher must wait for pending clips"
    finally:
        allow_close.set()
        command.join(timeout=3)
        if launcher.ident is not None:
            launcher.join(timeout=3)
    assert returned.is_set(), "Both shutdown callers must finish"
    assert not node._worker.is_alive(), "Join the acquisition worker"
