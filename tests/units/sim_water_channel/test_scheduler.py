"""Tests for independent simulated-physics and sensor schedules."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from flowgames.sim_water_channel import channel_launcher
from flowgames.sim_water_channel.channel import ChannelConfig


@dataclass
class _RecordingChannel:
    """Record state updates and topic publications from scheduler cycles."""

    updates: list[float] = field(default_factory=list)
    publications: dict[str, list[float]] = field(
        default_factory=lambda: {"drag": [], "flow": []}
    )
    now: float = 0.0

    def update_state(self) -> None:
        """Record one physics update at the current fake time."""
        self.updates.append(self.now)

    def publish_topic(self, topic: str) -> None:
        """Record one sensor publication at the current fake time."""
        self.publications[topic].append(self.now)


def test_channel_config_resolves_an_independent_physics_rate() -> None:
    """Explicit update_hz wins; otherwise the fastest sensor rate is used."""
    explicit = ChannelConfig(
        name="channel",
        cmd_topic="cmd",
        info_topic="info",
        sensor_publish_hz={"drag": 30.0, "flow": 7.0},
        state_update_config={"update_hz": 20.0},
    )
    defaulted = ChannelConfig(
        name="channel",
        cmd_topic="cmd",
        info_topic="info",
        sensor_publish_hz={"drag": 30.0, "flow": 7.0},
    )

    assert (
        explicit.state_update_hz == 20.0
    ), "state_update_config.update_hz should define the physics clock."
    assert (
        defaulted.state_update_hz == 30.0
    ), "Legacy configs should default to their fastest sensor rate."
    assert defaulted.resolved_state_update_config["update_hz"] == 30.0, (
        "The physics function should receive the same resolved clock rate as "
        "the scheduler."
    )


def _drive_until(
    channel: _RecordingChannel,
    schedule: channel_launcher._ChannelSchedule,
    stop: float,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, int]:
    """Drive scheduler deadlines deterministically through ``stop``."""
    counters = {topic: 0 for topic in schedule.next_publish}
    last_publish = {topic: 0.0 for topic in schedule.next_publish}

    def _now() -> float:
        return channel.now

    monkeypatch.setattr(channel_launcher.time, "perf_counter", _now)
    while schedule.soonest_deadline <= stop + 1e-12:
        channel.now = schedule.soonest_deadline
        channel_launcher._process_due_work(
            channel=channel,
            schedule=schedule,
            name="test-channel",
            last_publish_time=last_publish,
            publish_counter=counters,
            episodic_logger=None,
        )
    return counters


def test_mixed_sensor_rates_do_not_advance_physics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Incommensurate sensor deadlines never create extra physics steps."""
    schedule = channel_launcher._ChannelSchedule(
        update_period=1.0 / 30.0,
        next_update=0.0,
        publish_periods={"drag": 1.0 / 30.0, "flow": 1.0 / 7.0},
        next_publish={"drag": 0.0, "flow": 0.0},
    )
    channel = _RecordingChannel()

    counters = _drive_until(channel, schedule, 10.0, monkeypatch)

    assert len(channel.updates) == 301, (
        "30 Hz physics should update 301 times on the inclusive 0..10 s "
        f"grid, got {len(channel.updates)}."
    )
    assert counters == {"drag": 301, "flow": 71}, (
        "Sensor topics should retain their independent 30 Hz and 7 Hz "
        f"publication counts, got {counters}."
    )


def test_missed_physics_ticks_are_dropped_without_a_burst(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stalled loop performs one update and re-anchors one period ahead."""
    schedule = channel_launcher._ChannelSchedule(
        update_period=0.1,
        next_update=0.0,
        publish_periods={"drag": 0.1},
        next_publish={"drag": 0.0},
    )
    channel = _RecordingChannel()
    counters = {"drag": 0}
    last_publish = {"drag": 0.0}
    monkeypatch.setattr(
        channel_launcher.time, "perf_counter", lambda: channel.now
    )

    channel_launcher._process_due_work(
        channel,
        schedule,
        "test-channel",
        last_publish,
        counters,
        None,
    )
    channel.now = 0.45
    channel_launcher._process_due_work(
        channel,
        schedule,
        "test-channel",
        last_publish,
        counters,
        None,
    )
    channel_launcher._process_due_work(
        channel,
        schedule,
        "test-channel",
        last_publish,
        counters,
        None,
    )

    assert channel.updates == [0.0, 0.45], (
        "The 350 ms scheduling gap should be dropped, not replayed as "
        f"back-to-back updates; got {channel.updates}."
    )
    assert schedule.next_update == 0.55, (
        "After a missed tick the physics deadline should be one full period "
        f"after recovery, got {schedule.next_update}."
    )
