"""Tests for camera launcher pacing helpers."""

from __future__ import annotations

from typing import Any

import pytest

from flowgames.vision import camera_launcher


def test_image_update_does_not_consume_pair_for_flow() -> None:
    """Offset deadlines must not make an image-only update starve flow."""
    deadlines = {"image": 1.0, "flow": 1.005}
    consumed = {"image": 40, "flow": 40}

    assert camera_launcher._fresh_due_streams(
        now=1.0,
        sequence=41,
        next_publish=deadlines,
        last_sequences=consumed,
    ) == ["image"]
    consumed["image"] = 41
    # The same physical pair is still fresh for flow five milliseconds later.
    assert camera_launcher._fresh_due_streams(
        now=1.005,
        sequence=41,
        next_publish=deadlines,
        last_sequences=consumed,
    ) == ["flow"]
    consumed["flow"] = 41
    assert (
        camera_launcher._fresh_due_streams(
            now=1.010,
            sequence=41,
            next_publish=deadlines,
            last_sequences=consumed,
        )
        == []
    )


def test_stalled_streams_do_not_replay_consumed_pair() -> None:
    """Late streams can share a fresh pair, but never replay it to catch up."""
    deadlines = {"image": 0.0, "flow": 0.0, "seeding_density": 0.0}
    consumed = {stream: 20 for stream in deadlines}
    assert (
        camera_launcher._fresh_due_streams(
            now=10.0,
            sequence=20,
            next_publish=deadlines,
            last_sequences=consumed,
        )
        == []
    )
    assert camera_launcher._fresh_due_streams(
        now=10.0,
        sequence=21,
        next_publish=deadlines,
        last_sequences=consumed,
    ) == list(deadlines)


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
    assert logged_at == [0.55] * payload_count, (
        f"Expected one recovery payload set, got {logged_at}."
    )
    assert next_full_log[stream] == pytest.approx(0.65), (
        "Full logging should resume one complete interval after recovery."
    )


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

    assert config["camera_config"]["sim_config"]["frame_rate"] == 25.0, (
        "the simulated camera must default to the image publish rate"
    )


def test_default_sim_pacing_keeps_an_explicit_rate() -> None:
    """A configured frame rate wins over the derived default."""
    config: dict[str, Any] = {
        "sampling_hz": {"image": 25.0},
        "camera_config": {"sim_config": {"frame_rate": 5.0}},
    }

    camera_launcher._default_sim_pacing(config)

    assert config["camera_config"]["sim_config"]["frame_rate"] == 5.0, (
        "an explicit frame rate must not be overwritten"
    )


def test_default_sim_pacing_ignores_a_hardware_camera() -> None:
    """A camera config without a sim adjunct is left untouched."""
    config: dict[str, Any] = {
        "sampling_hz": {"image": 25.0},
        "camera_config": {"camera_model": "optolution"},
    }

    camera_launcher._default_sim_pacing(config)

    assert config["camera_config"] == {"camera_model": "optolution"}, (
        "a hardware camera config must gain no sim keys"
    )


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
