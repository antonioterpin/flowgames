"""Tests for camera launcher pacing helpers."""

from __future__ import annotations

from typing import Any

import pytest

from flowgames.vision import camera_launcher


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


@pytest.mark.parametrize("wandb", [True, False])
def test_full_payload_logging_forwards_the_wandb_choice(
    monkeypatch: pytest.MonkeyPatch, wandb: bool
) -> None:
    """Every payload of a due set goes out with the node's W&B choice."""
    forwarded: list[bool] = []

    def _record_log(**kwargs: Any) -> None:
        forwarded.append(kwargs["wandb"])

    monkeypatch.setattr(camera_launcher, "log_payload", _record_log)
    monkeypatch.setattr(camera_launcher.time, "perf_counter", lambda: 1.0)

    camera_launcher._log_full_payloads_if_due(
        stream="image",
        payloads=(
            (object(), "camera/image1", "image"),
            (object(), "camera/image2", "image"),
        ),
        now=1.0,
        full_log_periods={"image": 0.1},
        next_full_log={"image": 0.5},
        wandb=wandb,
    )

    assert forwarded == [wandb] * 2, f"Expected {[wandb] * 2}, got {forwarded}"
