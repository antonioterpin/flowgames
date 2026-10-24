"""Tests for camera launcher pacing helpers."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import jax
import numpy as np
import pytest

from flowgames.vision import camera_launcher, publisher


@pytest.mark.parametrize(
    ("stream", "payload_count"),
    [pytest.param("image", 2, id="image-pair"), pytest.param("flow", 1)],
)
def test_full_payload_logging_drops_deadline_debt(
    monkeypatch: pytest.MonkeyPatch,
    stream: str,
    payload_count: int,
) -> None:
    """Late full image/flow logs re-anchor instead of logging every frame."""
    now = 0.55
    logged_at: list[float] = []
    next_full_log = {stream: 0.1}
    full_log_periods = {stream: 0.1}
    kind = "image" if stream == "image" else "vector_field"
    payloads = tuple(
        (object(), f"camera/{stream}/{index}", kind)
        for index in range(payload_count)
    )

    def _record_log(**_: Any) -> None:
        logged_at.append(now)

    monkeypatch.setattr(camera_launcher, "log_payload", _record_log)
    monkeypatch.setattr(camera_launcher.time, "perf_counter", lambda: now)

    first_logged = camera_launcher._log_full_payloads_if_due(
        stream=stream,
        payloads=payloads,
        now=now,
        full_log_periods=full_log_periods,
        next_full_log=next_full_log,
    )
    duplicate_logged = camera_launcher._log_full_payloads_if_due(
        stream=stream,
        payloads=payloads,
        now=now,
        full_log_periods=full_log_periods,
        next_full_log=next_full_log,
    )

    assert first_logged is True, "One current payload set should log."
    assert duplicate_logged is False, "Missed payload slots must not replay."
    assert (
        logged_at == [0.55] * payload_count
    ), f"Expected one recovery payload set, got {logged_at}."
    assert next_full_log[stream] == pytest.approx(
        0.65
    ), "Full logging should resume one complete interval after recovery."


class _FrameSource:
    """A camera standing in for the selected backend's frame."""

    width = 640
    height = 480


def test_default_sim_pacing_follows_the_image_publish_rate() -> None:
    """An unconfigured simulated camera paces at the image rate."""
    config: dict[str, Any] = {
        "sampling_hz": {"image": 25.0, "flow": 10.0},
        "camera_config": {"sim_config": {"image_shape": [64, 64]}},
    }

    camera_launcher._default_sim_pacing(config)

    assert (
        config["camera_config"]["sim_config"]["frame_rate"] == 25.0
    ), "the simulated camera must default to the image publish rate"


def test_default_sim_pacing_keeps_an_explicit_rate() -> None:
    """A configured frame rate wins over the derived default."""
    config: dict[str, Any] = {
        "sampling_hz": {"image": 25.0},
        "camera_config": {"sim_config": {"frame_rate": 5.0}},
    }

    camera_launcher._default_sim_pacing(config)

    assert (
        config["camera_config"]["sim_config"]["frame_rate"] == 5.0
    ), "an explicit frame rate must not be overwritten"


def test_default_sim_pacing_ignores_a_hardware_camera() -> None:
    """A camera config without a sim adjunct is left untouched."""
    config: dict[str, Any] = {
        "sampling_hz": {"image": 25.0},
        "camera_config": {"camera_model": "optolution"},
    }

    camera_launcher._default_sim_pacing(config)

    assert config["camera_config"] == {
        "camera_model": "optolution"
    }, "a hardware camera config must gain no sim keys"


def test_estimator_input_defaults_to_the_camera_frame() -> None:
    """Without explicit values the estimator runs on the delivered frame."""
    shape = camera_launcher._estimator_input_shape({}, _FrameSource(), "flow")

    assert shape == (
        480,
        640,
    ), "the estimator input must default to the camera's frame"


def test_estimator_input_prefers_the_configured_shape() -> None:
    """Explicit input keys win over the camera's frame."""
    config = {"seeding_input_height": 32, "seeding_input_width": 48}

    shape = camera_launcher._estimator_input_shape(
        config, _FrameSource(), "seeding"
    )

    assert shape == (
        32,
        48,
    ), "explicit estimator input keys must win over the camera frame"


@pytest.mark.parametrize(
    ("output_config", "shape"),
    [
        (
            {
                "image_display_shape": [128, 128],
                "image_height": 16,
                "image_width": 16,
            },
            (128, 128),
        ),
        (
            {
                "image_display_shape": None,
                "image_height": 16,
                "image_width": 20,
            },
            (16, 20),
        ),
        ({}, (24, 32)),
    ],
)
def test_image_output_is_shared_without_changing_flow_inputs(
    monkeypatch: pytest.MonkeyPatch,
    output_config: dict[str, Any],
    shape: tuple[int, int],
) -> None:
    """Image output consumers share a pair; flow still uses acquired frames."""
    first = np.arange(24 * 32, dtype=np.uint8).reshape(24, 32)
    second = first + 1
    originals = (first.copy(), second.copy())
    node = MagicMock()
    node.stopping = False
    node.camera.height, node.camera.width = first.shape
    node.get_images.return_value = (first, second)
    node.latest_seq.return_value = 1
    flow = np.ones((4, 5, 2), dtype=np.float32)
    node.compute_flow.return_value = flow
    node.config = {"ff_estimator_config": {"estimator": "dis_jax"}}
    monkeypatch.setattr(
        publisher, "ImagePublisher", MagicMock(return_value=node)
    )
    for name in (
        "input_checks",
        "set_loggers",
        "log_value",
        "_publish_lifecycle_info",
    ):
        monkeypatch.setattr(camera_launcher, name, MagicMock())
    monkeypatch.setattr(
        camera_launcher,
        "create_component_loggers",
        MagicMock(return_value=(MagicMock(), MagicMock())),
    )
    monkeypatch.setattr(camera_launcher.gg, "finish", MagicMock())
    shutdown = MagicMock()
    shutdown.__enter__.return_value.stop = False
    monkeypatch.setattr(
        camera_launcher.gg, "GracefulShutdown", MagicMock(return_value=shutdown)
    )
    for method in ("collect", "freeze", "disable", "enable", "unfreeze"):
        monkeypatch.setattr(camera_launcher.gc, method, MagicMock())
    stats = MagicMock()
    monkeypatch.setattr(camera_launcher, "log_array_stats", stats)
    payloads: dict[str, Any] = {}

    def record_payloads(**kwargs: Any) -> None:
        payloads[kwargs["stream"]] = kwargs["payloads"]
        node.stopping = True

    monkeypatch.setattr(
        camera_launcher, "_log_full_payloads_if_due", record_payloads
    )
    camera_launcher.launch_camera(
        {
            "name": "camera",
            "info_topic": "/info",
            "first_episode_number": 0,
            "sampling_hz": {"image": 1000.0, "flow": 1000.0},
            "publish": {"image": True, "flow": True},
            "log": {"image": True, "flow": True},
            "flow_input_height": 12,
            "flow_input_width": 16,
            **output_config,
        },
        None,
        MagicMock(),
    )
    pair = stats.call_args_list[0].kwargs["array"]
    assert pair.shape == (*shape, 2), "Wrong shared image output shape"
    for index in (0, 1):
        logged = payloads["image"][index][0]
        np.testing.assert_array_equal(logged, pair[..., index])
    np.testing.assert_array_equal(
        node.publish_images.call_args.kwargs["image_pair"], pair
    )
    for actual, original in zip(
        node.compute_flow.call_args.args, originals, strict=True
    ):
        expected = camera_launcher.ensure_shape(
            original,
            target_height=12,
            target_width=16,
        ).astype(np.float32)
        np.testing.assert_array_equal(jax.device_get(actual), expected)
    np.testing.assert_array_equal(first, originals[0])
    np.testing.assert_array_equal(second, originals[1])
