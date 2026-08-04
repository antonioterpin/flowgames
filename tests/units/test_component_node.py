"""Tests for the ComponentNode shared lifecycle command handling.

Verifies the ``on_cmd`` dispatch contract (``stop``, ``stop_episode``,
``start_episode``), the ``episode_start_time`` validation errors, the
invalid-command rejection, and ``terminated()``'s guarantee that the
terminated info message is fully delivered (futures joined) before
returning. The TinyROS layer is bypassed by overriding ``__init__`` and
``publish`` on a concrete test subclass, mirroring how other unit tests
isolate nodes from the network runtime.
"""

from __future__ import annotations

from collections.abc import Iterator
from concurrent.futures import Future
from typing import Any, cast
from unittest.mock import MagicMock, patch

import pytest

from flowgames.component import ComponentNode


class _LifecycleNode(ComponentNode):
    """Concrete ComponentNode recording lifecycle calls, without TinyROS."""

    def __init__(self) -> None:
        """Initialize state directly, bypassing TinyNode networking."""
        self.info_topic = "system.info"
        self.name = "test_node"
        self.episode_number = 0
        self.stop_calls = 0
        self.set_loggers_calls = 0
        self.published: list[tuple[str, dict]] = []
        self.publish_futures: list[MagicMock] = []

    def publish(self, topic: str, message: dict) -> list[Future]:
        """Record the publish and hand back mock delivery futures."""
        self.published.append((topic, message))
        future = MagicMock()
        self.publish_futures.append(future)
        return [cast("Future", future)]

    def set_loggers(self) -> None:
        """Count logger refresh requests."""
        self.set_loggers_calls += 1

    def stop(self) -> None:
        """Count stop requests."""
        self.stop_calls += 1


@pytest.fixture
def node() -> _LifecycleNode:
    """A lifecycle node isolated from the TinyROS runtime."""
    return _LifecycleNode()


@pytest.fixture
def episode_logging() -> Iterator[tuple[MagicMock, MagicMock]]:
    """Patch episode logging helpers; yield (start_mock, stop_mock)."""
    with (
        patch("flowgames.component.start_episode_logging") as start_mock,
        patch("flowgames.component.stop_episode_logging") as stop_mock,
    ):
        yield start_mock, stop_mock


def test_on_cmd_stop_stops_node_and_closes_logging(
    node: _LifecycleNode,
    episode_logging: tuple[MagicMock, MagicMock],
) -> None:
    """'stop' stops the node and ends episode logging without a successor."""
    _start_mock, stop_mock = episode_logging

    node.on_cmd({"command": "stop"})

    stop_mock.assert_called_once_with(create_next_logger=False)
    assert (
        node.stop_calls == 1
    ), f"'stop' should call stop() exactly once, got {node.stop_calls}."
    assert (
        node.published == []
    ), f"'stop' should not publish any info message, got {node.published}."


def test_on_cmd_stop_episode_rolls_episode_and_reports_ready(
    node: _LifecycleNode,
    episode_logging: tuple[MagicMock, MagicMock],
) -> None:
    """'stop_episode' bumps the episode, refreshes loggers, reports ready."""
    _start_mock, stop_mock = episode_logging

    node.on_cmd({"command": "stop_episode"})

    assert node.episode_number == 1, (
        f"'stop_episode' should increment episode_number to 1, got "
        f"{node.episode_number}."
    )
    stop_mock.assert_called_once_with()
    assert node.set_loggers_calls == 1, (
        f"'stop_episode' should refresh loggers once, got "
        f"{node.set_loggers_calls}."
    )
    assert len(node.published) == 1, (
        f"'stop_episode' should publish exactly one info message, got "
        f"{node.published}."
    )
    topic, msg = node.published[0]
    assert (
        topic == "system.info"
    ), f"Ready info should go to the info topic, got '{topic}'."
    assert (
        msg["state"] == "ready"
    ), f"'stop_episode' should report state 'ready', got {msg}."


@pytest.mark.parametrize("episode_start_time", [12.5, 3, "2.5"])
def test_on_cmd_start_episode_starts_logging_and_reports_ready(
    node: _LifecycleNode,
    episode_logging: tuple[MagicMock, MagicMock],
    episode_start_time: Any,
) -> None:
    """'start_episode' starts episode logging with the numeric start time."""
    start_mock, _stop_mock = episode_logging

    node.on_cmd(
        {
            "command": "start_episode",
            "data": {"episode_start_time": episode_start_time},
        }
    )

    start_mock.assert_called_once_with(
        episode_start_time=float(episode_start_time)
    )
    assert len(node.published) == 1, (
        f"'start_episode' should publish exactly one info message, got "
        f"{node.published}."
    )
    assert node.published[0][1]["state"] == "ready", (
        f"'start_episode' should report state 'ready', got "
        f"{node.published[0][1]}."
    )


def test_on_cmd_start_episode_requires_episode_start_time(
    node: _LifecycleNode,
    episode_logging: tuple[MagicMock, MagicMock],
) -> None:
    """'start_episode' without episode_start_time raises ValueError."""
    start_mock, _stop_mock = episode_logging

    with pytest.raises(
        ValueError,
        match=r"start_episode requires 'episode_start_time' in command data",
    ):
        node.on_cmd({"command": "start_episode", "data": {}})

    start_mock.assert_not_called()


@pytest.mark.parametrize("bad_time", ["soon", [1.0], {"t": 1.0}])
def test_on_cmd_start_episode_rejects_non_numeric_start_time(
    node: _LifecycleNode,
    episode_logging: tuple[MagicMock, MagicMock],
    bad_time: Any,
) -> None:
    """'start_episode' with a non-numeric start time raises ValueError."""
    start_mock, _stop_mock = episode_logging

    with pytest.raises(
        ValueError,
        match=r"start_episode requires a numeric 'episode_start_time'",
    ):
        node.on_cmd(
            {
                "command": "start_episode",
                "data": {"episode_start_time": bad_time},
            }
        )

    start_mock.assert_not_called()


def test_on_cmd_rejects_unknown_command(
    node: _LifecycleNode,
    episode_logging: tuple[MagicMock, MagicMock],
) -> None:
    """An unknown command reaches _on_cmd and raises ValueError."""
    with pytest.raises(
        ValueError, match=r"Received invalid command: warp_drive"
    ):
        node.on_cmd({"command": "warp_drive"})

    assert (
        node.stop_calls == 0
    ), "An invalid command must not trigger any lifecycle action."
    assert node.published == [], (
        f"An invalid command must not publish anything, got "
        f"{node.published}."
    )


def test_terminated_publishes_state_and_joins_futures(
    node: _LifecycleNode,
) -> None:
    """terminated() publishes 'terminated' and waits on every future."""
    node.terminated()

    assert len(node.published) == 1, (
        f"terminated() should publish exactly one info message, got "
        f"{node.published}."
    )
    topic, msg = node.published[0]
    assert (
        topic == "system.info"
    ), f"Terminated info should go to the info topic, got '{topic}'."
    assert (
        msg["state"] == "terminated"
    ), f"terminated() should report state 'terminated', got {msg}."
    assert len(node.publish_futures) == 1, (
        f"Exactly one delivery future should exist, got "
        f"{len(node.publish_futures)}."
    )
    assert (
        node.publish_futures[0].result.call_count == 1
    ), "terminated() must await its delivery future exactly once"
    timeout_s = node.publish_futures[0].result.call_args.kwargs["timeout"]
    assert (
        0.0 < timeout_s <= 2.0
    ), "terminated() must use the bounded lifecycle delivery budget"
