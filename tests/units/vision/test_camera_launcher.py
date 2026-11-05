"""Tests for camera launcher pacing helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from flowgames.vision import camera_launcher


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


@pytest.mark.parametrize("format_", ["png", "jpg"])
def test_full_payload_logging_forwards_the_format(
    monkeypatch: pytest.MonkeyPatch, format_: str
) -> None:
    """The periodic full images go out in the node's image format."""
    forwarded: list[str] = []

    def _record_log(**kwargs: Any) -> None:
        forwarded.append(kwargs["format"])

    monkeypatch.setattr(camera_launcher, "log_payload", _record_log)
    monkeypatch.setattr(camera_launcher.time, "perf_counter", lambda: 1.0)

    camera_launcher._log_full_payloads_if_due(
        stream="image",
        payloads=((object(), "netcam/image", "image"),),
        now=1.0,
        full_log_periods={"image": 0.1},
        next_full_log={"image": 0.5},
        format=format_,
    )

    assert forwarded == [format_], f"Expected {[format_]}, got {forwarded}"


def test_an_episode_image_is_named_by_its_episode() -> None:
    """Four digits, zero-padded: <name>/0007, a pair's frames suffixed."""
    frame = np.full((4, 4, 1), 3, np.uint8)
    pair = np.stack(
        [np.full((4, 4), 1, np.uint8), np.full((4, 4), 2, np.uint8)], axis=-1
    )

    single = camera_launcher._episode_image_payloads("netcam", frame, 7)
    paired = camera_launcher._episode_image_payloads("vision", pair, 12)

    assert [(n, k) for _, n, k in single] == [
        ("netcam/0007", "image")
    ], f"One frame, named by its episode, got {single}"
    assert [n for _, n, _ in paired] == [
        "vision/0012_image1",
        "vision/0012_image2",
    ], f"A pair's frames, named by episode and frame, got {paired}"
    np.testing.assert_array_equal(single[0][0], frame[..., 0])


def _episode_logger(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[dict[str, Any]], Any]:
    """Records the episode images logged; returns them and a logging call.

    The call takes the episode and its elapsed time, with the image's time
    at 30 s, and logs one frame as camera_launcher would.
    """
    logged: list[dict[str, Any]] = []
    monkeypatch.setattr(
        camera_launcher, "log_payload", lambda **kw: logged.append(kw)
    )
    logged_episodes: dict[str, int] = {}

    def log(episode: int, elapsed_s: float | None, **at: Any) -> bool:
        return camera_launcher._log_episode_payloads_if_due(
            stream="image",
            payloads=((object(), f"netcam/{episode:04d}", "image"),),
            episode=episode,
            acquired_at=elapsed_s,
            episode_start_time=0.0,
            at_s=at.get("at_s", {"image": 30.0}),
            logged_episodes=logged_episodes,
            wandb=False,
            format="jpg",
        )

    return logged, log


def test_the_episode_image_is_logged_once_at_its_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not before log_full_at_s, once after it, again the next episode."""
    logged, log = _episode_logger(monkeypatch)

    results = [
        log(0, 10.0),  # too soon
        log(0, 30.2),  # due
        log(0, 31.0),  # already logged this episode
        log(1, 5.0),  # the next episode, too soon
        log(1, 30.0),  # due again
    ]

    assert results == [
        False,
        True,
        False,
        False,
        True,
    ], f"Logged at its time, once an episode, got {results}"
    assert [kw["prefix"] for kw in logged] == [
        "netcam/0000",
        "netcam/0001",
    ], f"One image an episode, got {logged}"
    first = logged[0]
    assert (first["with_step"], first["format"], first["wandb"]) == (
        False,
        "jpg",
        False,
    ), f"No step, the node's format and W&B choice, got {first}"


@pytest.mark.parametrize(
    ("elapsed_s", "at_s"),
    [
        pytest.param(None, {"image": 30.0}, id="between-episodes"),
        pytest.param(45.0, {}, id="no-time-set"),
        pytest.param(45.0, {"image": None}, id="time-off"),
    ],
)
def test_no_episode_image_without_an_episode_or_a_time(
    monkeypatch: pytest.MonkeyPatch,
    elapsed_s: float | None,
    at_s: dict[str, float | None],
) -> None:
    """Nothing is logged between episodes or without a time to log at."""
    logged, log = _episode_logger(monkeypatch)

    assert log(0, elapsed_s, at_s=at_s) is False, "Nothing due"
    assert logged == [], f"Nothing logged, got {logged}"


def test_a_pair_is_logged_as_image1_and_image2() -> None:
    """Each frame of a PIV pair is a full image of its own."""
    pair = np.stack(
        [np.full((4, 4), 1, np.uint8), np.full((4, 4), 2, np.uint8)], axis=-1
    )

    payloads = camera_launcher._full_image_payloads("camera", pair)

    assert [(name, kind) for _, name, kind in payloads] == [
        ("camera/image1", "image"),
        ("camera/image2", "image"),
    ], f"A pair's names are unchanged, got {payloads}"
    np.testing.assert_array_equal(payloads[1][0], pair[..., 1])


def test_a_single_frame_is_logged_as_one_image() -> None:
    """Single-frame acquisition logs its one frame, named image."""
    frame = np.full((4, 4, 1), 3, np.uint8)

    payloads = camera_launcher._full_image_payloads("camera", frame)

    assert [(name, kind) for _, name, kind in payloads] == [
        ("camera/image", "image"),
    ], f"One frame, one image, got {payloads}"
    np.testing.assert_array_equal(payloads[0][0], frame[..., 0])
