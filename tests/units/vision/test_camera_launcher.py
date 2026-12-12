"""Tests for camera launcher pacing and sample logging."""

from __future__ import annotations

from itertools import count
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, PropertyMock

import numpy as np
import pytest

import flowgames.logging as component_logging
from flowgames.vision import camera_launcher, publisher, utils


@pytest.mark.parametrize(
    ("stream", "payload_count"),
    [pytest.param("image", 1, id="image-pair"), pytest.param("flow", 1)],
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


def test_stored_image_pairs_are_eight_bit() -> None:
    """Simulated float frames are stored like hardware uint8 frames."""
    hardware = np.zeros((4, 4, 2), np.uint8)
    assert (
        camera_launcher._as_uint8_pair(hardware) is hardware
    ), "Hardware pairs are stored without a copy."
    pair = camera_launcher._as_uint8_pair(
        np.array([[[0.4, 254.6], [-3.0, 300.0]]], np.float32)
    )
    assert pair.dtype == np.uint8, "Stored pairs use one byte per pixel."
    np.testing.assert_array_equal(pair, [[[0, 255], [0, 255]]])


def test_full_payloads_are_not_logged_between_episodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resets and shutdown store no images or flows, even when due."""
    logged: list[str] = []
    monkeypatch.setattr(
        camera_launcher, "log_payload", lambda **kw: logged.append(kw["prefix"])
    )
    next_full_log = {"image": 0.0}
    assert not camera_launcher._log_full_payloads_if_due(
        stream="image",
        payloads=((object(), "camera/image1", "image"),),
        now=1.0,
        full_log_periods={"image": 0.001},
        next_full_log=next_full_log,
        episode_active=False,
    ), "A due payload must wait for the next episode."
    assert logged == [], "Nothing may be logged between episodes."
    assert next_full_log == {"image": 0.0}, "The schedule must not advance."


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


def test_camera_publish_metrics_share_only_their_stream_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One camera cycle keeps three publications and router scores distinct."""
    image = np.ones((2, 2), dtype=np.uint8)
    flow = np.stack([image, image * 2], axis=-1)
    camera = MagicMock()
    camera.camera = SimpleNamespace(height=2, width=2)
    type(camera).stopping = PropertyMock(side_effect=[False, True, True])
    camera.get_image_snapshot.return_value = (1, image, image)
    camera.filter_flow.return_value = flow
    camera.compute_flow.return_value = flow
    camera.compute_seeding_density.return_value = image
    camera.flow_choice.return_value = 1
    camera.flow_logits.return_value = [0.25, 0.75]
    summary, episodic = MagicMock(), MagicMock()
    state = component_logging.LoggingState(
        summary_start_time=0.0, episode_start_time=0.0
    )
    ticks = count(1)
    clock = SimpleNamespace(perf_counter=lambda: next(ticks) / 100.0)
    for module in (camera_launcher, component_logging, utils):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(component_logging, "logging_state", state)
    monkeypatch.setattr(camera_launcher, "logging_state", state)
    monkeypatch.setattr(camera_launcher, "gc", MagicMock())
    transport = MagicMock()
    transport.GracefulShutdown.return_value.__enter__.return_value.stop = False
    monkeypatch.setattr(camera_launcher, "gg", transport)
    monkeypatch.setattr(camera_launcher, "os", SimpleNamespace(environ={}))
    monkeypatch.setattr(camera_launcher, "input_checks", MagicMock())
    monkeypatch.setattr(camera_launcher, "_publish_lifecycle_info", MagicMock())
    monkeypatch.setattr(
        camera_launcher, "_wait_for_initial_image_pair", MagicMock()
    )
    monkeypatch.setattr(
        camera_launcher, "align_to_period_grid", MagicMock(return_value=0.0)
    )
    monkeypatch.setattr(
        camera_launcher,
        "create_component_loggers",
        MagicMock(return_value=(summary, episodic)),
    )
    monkeypatch.setattr(
        publisher, "ImagePublisher", MagicMock(return_value=camera)
    )

    camera_launcher.launch_camera(
        {
            "name": "vision",
            "info_topic": "info",
            "first_episode_number": 0,
            "image_topic": "image",
            "flow_topic": "flow",
            "seeding_density_topic": "seed",
            "sampling_hz": {"image": 30, "flow": 30, "seeding_density": 30},
        },
        MagicMock(),
        MagicMock(),
    )

    summary.error.assert_not_called()
    calls = [call.kwargs for call in episodic.dictionary.call_args_list]
    publications = [
        call for call in calls if any("dt_pub_" in key for key in call["data"])
    ]
    assert [list(call["data"]) for call in publications] == [
        ["vision/publish_images_fn_time_s", "vision/dt_pub_img_s"],
        ["vision/publish_flow_fn_time_s", "vision/dt_pub_flow_s"],
        ["vision/publish_seeding_density_fn_time_s", "vision/dt_pub_seed_s"],
    ], "Each publication must retain its own pair of timing metrics."
    assert (
        len({call["step"] for call in publications}) == 3
    ), "Independent camera publications need separate steps."
    times = [call["custom_step"]["time"] for call in publications]
    assert (
        times[0] < times[1] < times[2]
    ), "The publication rows must keep their individual completion timestamps."
    assert [
        call["data"] for call in calls if "flow/choice" in call["data"]
    ] == [
        {"flow/choice": 1.0, "flow/logit_0": 0.25, "flow/logit_1": 0.75}
    ], "All scores from one routing decision must appear together once."
