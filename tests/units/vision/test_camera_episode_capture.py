"""Episode snapshots use acquisition time even when processing is delayed."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.vision import camera_launcher, publisher


@pytest.mark.parametrize(
    ("acquired_at", "capture_at_s", "episode_start", "expected"),
    [
        pytest.param(129.9, 30.0, 100.0, False, id="before-deadline"),
        pytest.param(99.9, 0.0, 100.0, False, id="pre-episode-buffer"),
        pytest.param(99.9, 30.0, 100.0, False, id="previous-episode-buffer"),
        pytest.param(130.0, 30.0, 100.0, True, id="at-deadline"),
        pytest.param(130.05, 30.0, 100.0, True, id="after-deadline"),
        pytest.param(100.0, 0.0, 100.0, True, id="at-episode-start"),
        pytest.param(None, 30.0, 100.0, False, id="no-acquisition-time"),
        pytest.param(130.0, 30.0, None, False, id="between-episodes"),
    ],
)
def test_launcher_uses_acquisition_time_for_episode_capture(
    monkeypatch: pytest.MonkeyPatch,
    acquired_at: float | None,
    capture_at_s: float,
    episode_start: float | None,
    expected: bool,
) -> None:
    """Processing at 30.1 s must save only frames acquired at the deadline."""
    frame = np.full((4, 4), 7, np.uint8)
    node = MagicMock()
    node.stopping = False
    node.episode_number = 7
    node.camera = SimpleNamespace(height=4, width=4)

    def snapshot():
        node.stopping = True
        return 1, (frame,), acquired_at

    node.get_image_snapshot.side_effect = snapshot
    monkeypatch.setattr(publisher, "ImagePublisher", lambda **kwargs: node)
    logger = MagicMock()
    monkeypatch.setattr(
        camera_launcher,
        "create_component_loggers",
        lambda **kw: (logger, logger),
    )
    monkeypatch.setattr(camera_launcher, "set_loggers", MagicMock())
    monkeypatch.setattr(camera_launcher, "input_checks", MagicMock())
    monkeypatch.setattr(camera_launcher, "_publish_lifecycle_info", MagicMock())
    monkeypatch.setattr(
        camera_launcher, "_wait_for_initial_images", lambda *a, **kw: (frame,)
    )
    monkeypatch.setattr(camera_launcher, "gc", MagicMock())
    monkeypatch.setattr(camera_launcher, "os", SimpleNamespace(environ={}))
    shutdown = MagicMock()
    shutdown.__enter__.return_value.stop = False
    monkeypatch.setattr(
        camera_launcher.gg, "GracefulShutdown", lambda: shutdown
    )
    monkeypatch.setattr(camera_launcher.gg, "finish", MagicMock())
    monkeypatch.setattr(camera_launcher.time, "perf_counter", lambda: 130.1)
    monkeypatch.setattr(
        camera_launcher.logging_state, "episode_start_time", episode_start
    )
    logged = MagicMock()
    monkeypatch.setattr(camera_launcher, "log_payload", logged)

    camera_launcher.launch_camera(
        {
            "name": "network_camera",
            "info_topic": "/info",
            "first_episode_number": 7,
            "run_start_time": 130.1,
            "camera_config": {},
            "sampling_hz": {"image": 1.0},
            "publish": {"image": False, "flow": False},
            "log": {"image": False, "flow": False},
            "log_full_at_s": {"image": capture_at_s},
            "log_full_wandb": False,
        },
        MagicMock(),
        MagicMock(),
    )

    logger.error.assert_not_called()
    node.get_image_snapshot.assert_called_once()
    assert logged.call_count == int(expected), "Capture must use frame age."
    if expected:
        assert (
            logged.call_args.kwargs["prefix"] == "network_camera/0007"
        ), "The eligible frame must be saved under its episode."
        np.testing.assert_array_equal(logged.call_args.kwargs["value"], frame)
