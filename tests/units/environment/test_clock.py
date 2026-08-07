"""Tests for the environment clock (config parsing and tick loop)."""

from __future__ import annotations

import threading
import time

import pytest

from flowgames.environment.clock import ClockConfig, run_clock

# A rate fast enough that a full episode of ticks completes in well under
# a second of wall time, so loop tests stay fast. Ticks are real time, so
# the rate alone sets both the simulated step and the wall period.
_FAST = ClockConfig(topic="clock", tick_hz=90_000.0)

_JOIN_TIMEOUT_S = 5.0


class _Harness:
    """Drives run_clock in a thread against scriptable callbacks."""

    def __init__(self, config: ClockConfig, *, max_ticks: int | None) -> None:
        self.config = config
        self.published: list[float] = []
        self.accept = True
        self.active = False
        self.new_episode_requests = 0
        self.stop = threading.Event()
        self._thread = threading.Thread(
            target=run_clock,
            kwargs={
                "config": config,
                "publish": self._publish,
                "episode_active": lambda: self.active,
                "stop": self.stop,
                "request_new_episode": self._request,
                "max_ticks": max_ticks,
            },
            daemon=True,
        )

    def _publish(self, t: float) -> bool:
        if not self.accept:
            return False
        self.published.append(t)
        return True

    def _request(self) -> None:
        self.new_episode_requests += 1

    def __enter__(self) -> _Harness:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self._thread.join(timeout=_JOIN_TIMEOUT_S)
        assert (
            not self._thread.is_alive()
        ), "run_clock did not stop after the stop event"

    def wait_for(self, predicate, timeout_s: float = 3.0) -> None:
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            if predicate():
                return
            time.sleep(0.001)
        raise AssertionError("condition not reached within timeout")


class TestClockConfig:
    """Validation and derived quantities of ClockConfig."""

    def test_derived_periods(self) -> None:
        """Both periods are 1/tick_hz: the clock ticks in real time."""
        cfg = ClockConfig(topic="clock", tick_hz=30.0)
        assert cfg.dt_s == pytest.approx(1.0 / 30.0), "dt is 1/tick_hz"
        assert cfg.wall_period_s == pytest.approx(
            1.0 / 30.0
        ), "the wall period is the same 1/tick_hz"

    def test_simulated_and_wall_time_are_one_clock(self) -> None:
        """A tick advances simulated time by exactly what it waits.

        The clock used to carry a ``time_scale`` that ticked faster than
        real time while still advancing simulated time by ``1/tick_hz``.
        It scaled the env clock and the laws' timestamps but not the sim
        channel's physics or its sensor publishers, which stayed wall
        paced -- so an "accelerated" run silently coarsened the physics
        instead of reproducing the real-time one. Pin the one-clock
        invariant that replaced it.
        """
        cfg = ClockConfig.from_config({"topic": "clock", "tick_hz": 30.0})
        assert (
            cfg.wall_period_s == cfg.dt_s
        ), "simulated and wall seconds must be the same clock"

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("topic", ""),
            ("topic", 3),
            ("tick_hz", 0.0),
            ("tick_hz", -1.0),
            ("tick_hz", float("inf")),
            ("tick_hz", True),
        ],
    )
    def test_invalid_fields_raise(self, field: str, value: object) -> None:
        """Empty topics and non-positive rates are rejected."""
        kwargs: dict = {"topic": "clock", "tick_hz": 30.0}
        kwargs[field] = value
        with pytest.raises(ValueError, match="clock"):
            ClockConfig(**kwargs)

    def test_from_config_rejects_unknown_keys(self) -> None:
        """A typoed clock key fails instead of being ignored."""
        with pytest.raises(ValueError, match="unknown keys"):
            ClockConfig.from_config(
                {"topic": "clock", "tick_hz": 30.0, "time_scal": 1.0}
            )

    def test_from_config_rejects_missing_keys(self) -> None:
        """Topic and tick_hz are required; a non-dict block is rejected."""
        with pytest.raises(ValueError, match="missing keys"):
            ClockConfig.from_config({"topic": "clock"})
        with pytest.raises(ValueError, match="must be a dict"):
            ClockConfig.from_config("clock")  # type: ignore[arg-type]


class TestRunClock:
    """Behavior of the tick loop."""

    def test_publishes_time_sequence_and_requests_episode_end(self) -> None:
        """Ticks publish k * dt and the budget requests one episode end."""
        with _Harness(_FAST, max_ticks=5) as h:
            h.active = True
            h.wait_for(lambda: h.new_episode_requests == 1)
        assert h.published == pytest.approx(
            [k * _FAST.dt_s for k in range(5)]
        ), "published times are k * dt for exactly max_ticks ticks"
        assert (
            h.new_episode_requests == 1
        ), "the tick budget requests exactly one episode end"

    def test_idle_until_episode_active(self) -> None:
        """No ticks are published while no episode is running."""
        with _Harness(_FAST, max_ticks=None) as h:
            time.sleep(0.05)
            assert h.published == [], "no ticks before the episode starts"
            h.active = True
            h.wait_for(lambda: len(h.published) >= 3)

    def test_tick_count_restarts_each_episode(self) -> None:
        """An episode transition restarts the published sequence at 0."""
        with _Harness(_FAST, max_ticks=3) as h:
            h.active = True
            h.wait_for(lambda: h.new_episode_requests == 1)
            first = list(h.published)
            # Episode transition: inactive resets the tick count, so the
            # next episode observes the sequence from 0 again.
            h.active = False
            time.sleep(0.05)
            h.active = True
            h.wait_for(lambda: h.new_episode_requests == 2)
        assert first == pytest.approx(
            [k * _FAST.dt_s for k in range(3)]
        ), "the first episode publishes the sequence from 0"
        assert h.published[3:] == pytest.approx(
            [k * _FAST.dt_s for k in range(3)]
        ), "the next episode restarts the sequence from 0"

    def test_rejected_publish_does_not_advance_tick(self) -> None:
        """A rejected publish repeats the same tick value later."""
        with _Harness(_FAST, max_ticks=None) as h:
            h.accept = False
            h.active = True
            time.sleep(0.05)
            assert h.published == [], "rejected publishes record nothing"
            h.accept = True
            h.wait_for(lambda: len(h.published) >= 2)
        assert (
            h.published[0] == 0.0
        ), "rejected publishes do not advance the tick count"
        assert h.published[1] == pytest.approx(
            _FAST.dt_s
        ), "the tick after an accepted publish advances by dt"

    def test_no_repeated_episode_end_requests_while_waiting(self) -> None:
        """The exhausted clock idles without spamming requests or ticks."""
        with _Harness(_FAST, max_ticks=2) as h:
            h.active = True
            h.wait_for(lambda: h.new_episode_requests == 1)
            # The transition has not run yet (episode stays active): the
            # clock must idle, not spam further requests or ticks.
            time.sleep(0.05)
            assert (
                h.new_episode_requests == 1
            ), "an unanswered request is not repeated"
            assert (
                len(h.published) == 2
            ), "no ticks are published past the budget"

    def test_wall_pacing_matches_the_rate(self) -> None:
        """Consecutive ticks are separated by the wall period."""
        # 100 Hz -> 10 ms period; 5 ticks take >= 40 ms.
        cfg = ClockConfig(topic="clock", tick_hz=100.0)
        with _Harness(cfg, max_ticks=5) as h:
            start = time.perf_counter()
            h.active = True
            h.wait_for(lambda: h.new_episode_requests == 1)
            elapsed = time.perf_counter() - start
        assert (
            elapsed >= 4 * cfg.wall_period_s
        ), "ticks are paced at the wall period"

    def test_stop_ends_loop_promptly(self) -> None:
        """Setting the stop event ends the loop within the join timeout."""
        h = _Harness(_FAST, max_ticks=None)
        with h:
            h.active = True
            h.wait_for(lambda: len(h.published) >= 1)
        # __exit__ asserted the thread joined within the timeout.
