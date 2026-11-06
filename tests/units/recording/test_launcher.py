"""Recording launcher readiness and cleanup across normal and failed exits."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from flowgames.recording import launcher


@pytest.mark.parametrize(
    "outcome", ["normal", "cancelled", "failed", "close_failed"]
)
def test_launcher_finishes_every_exit(
    monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Startup and shutdown failures preserve lifecycle cleanup."""
    logger = Mock()
    node = Mock(stopping=True)
    node.startup.return_value = outcome != "cancelled"
    if outcome == "failed":
        node.startup.side_effect = RuntimeError("source failed")
    if outcome == "close_failed":
        node.stop.side_effect = RuntimeError("close failed")
    monkeypatch.setattr(
        launcher,
        "create_component_loggers",
        Mock(return_value=(logger, logger)),
    )
    monkeypatch.setattr(launcher, "set_loggers", Mock())
    monkeypatch.setattr(launcher, "RecordingNode", Mock(return_value=node))
    monkeypatch.setattr(
        launcher.gg,
        "GracefulShutdown",
        lambda: nullcontext(SimpleNamespace(stop=False)),
    )
    finish = Mock()
    monkeypatch.setattr(launcher.gg, "finish", finish)
    config = {
        "name": "recording",
        "first_episode_number": 0,
        "command_topic": "record.cmd",
        "info_topic": "info",
        "camera_config": {"url": "stream"},
    }
    if outcome == "close_failed":
        with pytest.raises(RuntimeError, match="close failed"):
            launcher.launch_recording(config, None, Mock())
    else:
        launcher.launch_recording(config, None, Mock())
    assert node.ready.call_count == int(
        outcome in ("normal", "close_failed")
    ), "Announce readiness only after successful startup"
    assert node.fatal.call_count == int(
        outcome == "failed"
    ), "Report failed startup to the environment"
    node.stop.assert_called_once()
    node.terminated.assert_called_once()
    finish.assert_called_once()
