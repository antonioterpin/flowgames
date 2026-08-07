"""Tests for the shared derived-rate rules.

``flowgames.rates`` holds the relationships between rates that are not
chosen independently: an observer pulls faster than the topic it
measures, a lifecycle poll is capped below the command loop, and every
page measures a rate over the same window. A component's own rates are
not there -- they come from the component config, which is the same file
on hardware and in simulation.
"""

from __future__ import annotations

import inspect

import pytest

from experiments.viewer_demo.setup_v0 import components
from flowgames.rates import (
    MAX_STATUS_HZ,
    PULL_HEADROOM,
    RATE_WINDOW_S,
    pull_hz_for,
    status_hz_for,
)
from flowgames.viewer.streams import TopicStreamBuffer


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
    assert (
        PULL_HEADROOM > 1.0
    ), f"a headroom of {PULL_HEADROOM} would not clear the topic rate"


def test_the_device_rate_is_the_same_on_both_backends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One config drives hardware and simulation alike.

    Only the publish rate is free. ``measure_hz`` is a property of the
    device -- the GSV-3 amplifier serves a fixed set of datarates -- so
    the simulated sensor takes the value the amp would use, and a sim run
    reads its device at the rate a deployment reads at.
    """
    monkeypatch.setattr(components, "RUN_ON_HARDWARE", True)
    on_hw = components._torque_config(sampling_hz=30.0)
    monkeypatch.setattr(components, "RUN_ON_HARDWARE", False)
    in_sim = components._torque_config(sampling_hz=30.0)

    assert on_hw["measure_hz"] == in_sim["measure_hz"], (
        "the device rate must not depend on the backend, got"
        f" {on_hw['measure_hz']} vs {in_sim['measure_hz']}"
    )
    assert (
        on_hw["sampling_hz"] == in_sim["sampling_hz"] == 30.0
    ), "the publish rate is the caller's choice on either backend"


def test_the_rate_window_is_shared_by_both_pages() -> None:
    """One window, so a stream reads the same on the viewer and dashboard.

    A rate badge is what a protocol step is judged on, so the number must
    not depend on which page is open.
    """
    default = inspect.signature(TopicStreamBuffer.get_hz).parameters["window_s"]
    assert default.default == pytest.approx(
        RATE_WINDOW_S
    ), f"the viewer must measure over the shared window, got {default.default}"
    assert RATE_WINDOW_S > 0.0, "a rate window must be a positive duration"
