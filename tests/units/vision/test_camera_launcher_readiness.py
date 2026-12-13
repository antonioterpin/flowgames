"""Camera launcher's bounded first-frame supervision."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from tinyros import TinyNetworkConfig, TinyNodeDescription, TinySubscription

from flowgames.vision.camera_launcher import _wait_for_initial_image_pair
from flowgames.vision.utils import input_checks


class _Clock:
    """Deterministic clock for the first-pair polling loop."""

    value = 0.0

    def now(self) -> float:
        """Return fake monotonic time."""
        return self.value

    def sleep(self, duration: float) -> None:
        """Advance fake time."""
        self.value += max(duration, 0.01)


class _Publisher:
    """Camera publisher facade exposing worker health and no frames."""

    stopping = False

    def __init__(self, *, alive: bool, error: str | None = None) -> None:
        self.alive = alive
        self.error = error

    def get_images(self) -> tuple[None, None]:
        """Return no initial pair."""
        return None, None

    def camera_worker_alive(self) -> bool:
        """Return scripted worker liveness."""
        return self.alive

    def camera_worker_error(self) -> str | None:
        """Return terminal worker context."""
        return self.error

    def last_acquisition_error(self) -> str | None:
        """Return latest non-terminal acquisition context."""
        return "last grab timed out"


def test_initial_pair_wait_reports_worker_death_before_first_frame() -> None:
    """A dead worker immediately fails instead of leaving a live shell."""
    clock = _Clock()
    logger = MagicMock()
    publisher = _Publisher(
        alive=False, error="camera start failed: camera unplugged"
    )

    with pytest.raises(
        RuntimeError,
        match=r"worker exited.*camera start failed: camera unplugged",
    ):
        _wait_for_initial_image_pair(
            publisher,
            node_name="camera",
            timeout_s=60.0,
            shutdown_requested=lambda: False,
            logger=logger,
            now=clock.now,
            sleep=clock.sleep,
        )

    assert logger.error.called, "Worker death must be recorded in Goggles"


def test_initial_pair_wait_observes_shutdown() -> None:
    """Shutdown interrupts the pre-ready wait and returns for cleanup."""
    clock = _Clock()
    result = _wait_for_initial_image_pair(
        _Publisher(alive=True),
        node_name="camera",
        timeout_s=60.0,
        shutdown_requested=lambda: True,
        logger=MagicMock(),
        now=clock.now,
        sleep=clock.sleep,
    )

    assert result is None, "Shutdown must interrupt the first-pair wait"


@pytest.mark.parametrize("bad_value", [True, 0, -1.0, float("inf")])
def test_camera_config_rejects_invalid_first_pair_timeout(
    bad_value: object,
) -> None:
    """The camera's startup budget must be a positive finite number."""
    network = TinyNetworkConfig(
        nodes={
            "camera": TinyNodeDescription(port=5501, host="localhost"),
            "env": TinyNodeDescription(port=5502, host="localhost"),
        },
        connections={
            "env": {
                "/command": (TinySubscription(actor="camera", cb_name="on_cmd"),)
            },
            "camera": {
                "/info": (TinySubscription(actor="env", cb_name="on_info"),),
                "/images": (TinySubscription(actor="env", cb_name="on_images"),),
            },
        },
    )
    config = {
        "name": "camera",
        "command_topic": "/command",
        "info_topic": "/info",
        "sampling_hz": {"image": 20.0},
        "camera_config": {},
        "image_topic": "/images",
        "image_width": 16,
        "image_height": 16,
        "publish": {"image": True},
        "log": {"image": False},
        "first_image_pair_timeout_s": bad_value,
    }

    with pytest.raises(ValueError, match=r"positive finite"):
        input_checks(config, network)
