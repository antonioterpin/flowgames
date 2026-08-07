"""Tests for the shared derived-rate rules.

``flowgames.rates`` holds the relationships between rates that are not
chosen independently -- a sensor oversamples what it publishes, an
observer pulls faster than the topic it measures, a lifecycle poll is
capped below the command loop. Each rule was written out at its call
site before, so the same expression lived in more than one file; these
pin the behaviour now that there is a single definition.
"""

from __future__ import annotations

import inspect

import pytest

from experiments.viewer_demo.setup_v0 import components
from flowgames.rates import (
    MAX_STATUS_HZ,
    MIN_MEASURE_HZ,
    PULL_HEADROOM,
    RATE_WINDOW_S,
    SENSOR_OVERSAMPLE,
    pull_hz_for,
    sim_measure_hz_for,
    status_hz_for,
)
from flowgames.viewer.streams import TopicStreamBuffer


def test_measure_hz_oversamples_the_publish_rate() -> None:
    """Above the floor, the device is read faster than it publishes."""
    assert sim_measure_hz_for(100.0) == pytest.approx(
        SENSOR_OVERSAMPLE * 100.0
    ), "a fast publisher must be oversampled by the configured factor"
    assert sim_measure_hz_for(100.0) > 100.0, (
        "a publish must never reuse a reading the previous publish already"
        " consumed"
    )


def test_measure_hz_floors_a_slow_publisher() -> None:
    """A slow publish rate must not crawl the read loop."""
    assert sim_measure_hz_for(1.0) == pytest.approx(
        MIN_MEASURE_HZ
    ), "below the floor the read loop stays at the floor"
    below = MIN_MEASURE_HZ / SENSOR_OVERSAMPLE / 2.0
    assert sim_measure_hz_for(below) == pytest.approx(
        MIN_MEASURE_HZ
    ), f"{below} Hz oversampled is under the floor, so the floor wins"
    assert sim_measure_hz_for(30.0) == pytest.approx(
        SENSOR_OVERSAMPLE * 30.0
    ), "the repo's default 30 Hz publisher is above the crossover"


def test_measure_hz_is_continuous_at_the_floor() -> None:
    """The two branches meet, so no publish rate is worse off than another."""
    crossover = MIN_MEASURE_HZ / SENSOR_OVERSAMPLE
    assert sim_measure_hz_for(crossover) == pytest.approx(
        MIN_MEASURE_HZ
    ), "the oversample and the floor must agree at the crossover"
    assert sim_measure_hz_for(crossover * 2) > sim_measure_hz_for(
        crossover
    ), "above the crossover the rate must keep rising"


def test_status_hz_caps_the_command_rate() -> None:
    """A fast command loop must not poll lifecycle at the command rate."""
    assert status_hz_for(100.0) == pytest.approx(
        MAX_STATUS_HZ
    ), "a 100 Hz command loop must not issue 100 lifecycle polls a second"
    assert status_hz_for(4.0) == pytest.approx(
        4.0
    ), "a loop slower than the cap polls at its own rate, not faster"


def test_pull_hz_clears_the_topic_rate() -> None:
    """The observer must out-poll the topic it measures.

    The freshness protocol delivers at most one fresh sample per poll, so
    a pull rate at or below the topic rate reads as the pull rate and the
    measured topic rate is silently wrong.
    """
    assert pull_hz_for(100.0) == pytest.approx(
        PULL_HEADROOM * 100.0
    ), "the pull rate is the topic rate plus the headroom"
    assert pull_hz_for(30.0) > 30.0, (
        "a pull rate at or below the topic rate would cap the measured"
        " rate at the pull rate"
    )


def test_the_headroom_is_a_margin_not_a_multiple_of_the_period() -> None:
    """Headroom above 1 is what makes the measured rate true."""
    assert (
        PULL_HEADROOM > 1.0
    ), f"a headroom of {PULL_HEADROOM} would not clear the topic rate"


def test_the_hardware_measure_rate_is_not_derived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On hardware the device dictates ``measure_hz``; nothing derives it.

    Only the publish rate is free. The GSV-3 amplifier serves a fixed set
    of datarates, so a hardware run takes ``measure_hz`` from the device
    config rather than computing it. Deriving it from the publish rate
    would silently ask the amp for a rate it cannot serve.
    """
    monkeypatch.setattr(components, "RUN_ON_HARDWARE", True)
    on_hw = components._torque_config(sampling_hz=30.0)
    assert on_hw["measure_hz"] == 1000, (
        "the amp's own datarate must win on hardware, got"
        f" {on_hw['measure_hz']}"
    )
    assert on_hw["measure_hz"] != pytest.approx(
        sim_measure_hz_for(30.0)
    ), "a hardware read rate must not be derived from the publish rate"

    monkeypatch.setattr(components, "RUN_ON_HARDWARE", False)
    in_sim = components._torque_config(sampling_hz=30.0)
    assert in_sim["measure_hz"] == pytest.approx(
        sim_measure_hz_for(30.0)
    ), "with no device, the sim read loop follows the publish rate"


def test_the_rate_window_is_shared_by_both_pages() -> None:
    """One window, so a stream reads the same on the viewer and dashboard.

    The two pages measured over 5.0 s and 4.0 s, so the same topic showed
    two different rates depending on which one was open -- and a run
    judged on the badge could pass on one page and fail on the other.
    """
    default = inspect.signature(TopicStreamBuffer.get_hz).parameters["window_s"]
    assert default.default == pytest.approx(
        RATE_WINDOW_S
    ), f"the viewer must measure over the shared window, got {default.default}"
    assert RATE_WINDOW_S > 0.0, "a rate window must be a positive duration"
