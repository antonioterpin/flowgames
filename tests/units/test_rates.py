"""Tests for the shared derived-rate rules.

``flowgames.rates`` holds the relationships between rates that are not
chosen independently -- a sensor oversamples what it publishes, an
observer pulls faster than the topic it measures, a lifecycle poll is
capped below the command loop. Each rule was written out at its call
site before, so the same expression lived in more than one file; these
pin the behaviour now that there is a single definition.
"""

from __future__ import annotations

import pytest

from flowgames.rates import (
    MAX_STATUS_HZ,
    MIN_MEASURE_HZ,
    PULL_HEADROOM,
    SENSOR_OVERSAMPLE,
    measure_hz_for,
    pull_hz_for,
    status_hz_for,
)


def test_measure_hz_oversamples_the_publish_rate() -> None:
    """Above the floor, the device is read faster than it publishes."""
    assert measure_hz_for(100.0) == pytest.approx(
        SENSOR_OVERSAMPLE * 100.0
    ), "a fast publisher must be oversampled by the configured factor"
    assert measure_hz_for(100.0) > 100.0, (
        "a publish must never reuse a reading the previous publish already"
        " consumed"
    )


def test_measure_hz_floors_a_slow_publisher() -> None:
    """A slow publish rate must not crawl the read loop."""
    assert measure_hz_for(1.0) == pytest.approx(
        MIN_MEASURE_HZ
    ), "below the floor the read loop stays at the floor"
    below = MIN_MEASURE_HZ / SENSOR_OVERSAMPLE / 2.0
    assert measure_hz_for(below) == pytest.approx(
        MIN_MEASURE_HZ
    ), f"{below} Hz oversampled is under the floor, so the floor wins"
    assert measure_hz_for(30.0) == pytest.approx(
        SENSOR_OVERSAMPLE * 30.0
    ), "the repo's default 30 Hz publisher is above the crossover"


def test_measure_hz_is_continuous_at_the_floor() -> None:
    """The two branches meet, so no publish rate is worse off than another."""
    crossover = MIN_MEASURE_HZ / SENSOR_OVERSAMPLE
    assert measure_hz_for(crossover) == pytest.approx(
        MIN_MEASURE_HZ
    ), "the oversample and the floor must agree at the crossover"
    assert measure_hz_for(crossover * 2) > measure_hz_for(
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
