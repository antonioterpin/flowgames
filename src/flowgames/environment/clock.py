"""Environment-produced clock topic for pacing open-loop agents.

The environment can publish a monotonically increasing simulated time as
an observation topic. An agent that lists the topic in its obs spec gets
a complete (steppable) observation only when a fresh tick has arrived,
so the tick rate bounds the whole observation-action loop and
``max_steps_per_episode`` ticks define the episode duration in simulated
seconds. Without this gate, an agent with no other observation
requirements steps as fast as the RPC round-trip allows and exhausts the
episode step budget in seconds (issue #146).

``time_scale`` decouples simulated time from wall-clock time: each tick
advances simulated time by ``1 / rate_hz`` seconds while the wall
interval between ticks is ``1 / (rate_hz * time_scale)``. On hardware
the scale must stay at 1.0 (the water channel runs in real time); larger
values compress a 60 s episode into a few wall seconds for validation
runs without hardware.
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Upper bound on the idle wait between checks while the clock is not
# ticking (episode transition, tick budget exhausted). Bounds the delay
# between an episode becoming active and its first tick.
_MAX_IDLE_WAIT_S = 0.05
_MIN_IDLE_WAIT_S = 0.001

_CLOCK_CONFIG_KEYS = frozenset({"topic", "rate_hz", "time_scale"})


@dataclass(frozen=True)
class ClockConfig:
    """Configuration for the environment clock topic.

    Attributes:
        topic: Name the ticks are published under. The topic is produced
            by the environment itself and must not collide with any bus
            topic the environment subscribes to or publishes.
        rate_hz: Tick rate in simulated time; each tick advances the
            published time by ``1 / rate_hz`` seconds.
        time_scale: Wall-clock speed-up factor. 1.0 ticks in real time;
            larger values tick faster while the published simulated time
            still advances by ``1 / rate_hz`` per tick.
    """

    topic: str
    rate_hz: float
    time_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate field types and ranges."""
        if not isinstance(self.topic, str) or not self.topic:
            raise ValueError("clock 'topic' must be a non-empty string")
        for name in ("rate_hz", "time_scale"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(
                    f"clock '{name}' must be a positive finite number, "
                    f"got {value!r}"
                )

    @property
    def dt_s(self) -> float:
        """Simulated seconds each tick advances the published time by."""
        return 1.0 / float(self.rate_hz)

    @property
    def wall_period_s(self) -> float:
        """Wall-clock seconds between consecutive ticks."""
        return 1.0 / (float(self.rate_hz) * float(self.time_scale))

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> ClockConfig:
        """Build a :class:`ClockConfig` from a config dict.

        Args:
            config: Mapping with a required ``topic``, a required
                ``rate_hz``, and an optional ``time_scale``.

        Returns:
            The validated clock configuration.

        Raises:
            ValueError: On unknown keys, missing required keys, or
                invalid field values.
        """
        if not isinstance(config, dict):
            raise ValueError(f"clock config must be a dict, got {type(config)}")
        unknown = set(config) - _CLOCK_CONFIG_KEYS
        if unknown:
            raise ValueError(
                f"clock config has unknown keys: {sorted(unknown)}"
            )
        missing = [k for k in ("topic", "rate_hz") if k not in config]
        if missing:
            raise ValueError(f"clock config missing keys: {missing}")
        return cls(
            topic=config["topic"],
            rate_hz=config["rate_hz"],
            time_scale=config.get("time_scale", 1.0),
        )


def run_clock(
    config: ClockConfig,
    *,
    publish: Callable[[float], bool],
    episode_active: Callable[[], bool],
    stop: threading.Event,
    request_new_episode: Callable[[], None],
    max_ticks: int | None = None,
    monotonic: Callable[[], float] | None = None,
) -> None:
    """Tick loop publishing simulated time while an episode is active.

    Publishes ``tick * config.dt_s`` for tick 0, 1, ... at a steady wall
    schedule of ``config.wall_period_s``. The tick count restarts at 0
    whenever the episode goes inactive (episode transition), so every
    episode observes the time sequence from 0. When ``max_ticks``
    accepted ticks have been published, a new episode is requested
    exactly once and the clock idles until the transition runs.

    A rejected publish (the environment drops topics during episode
    transitions) does not advance the tick count. Overruns snap the
    schedule forward instead of replaying missed ticks, so a stall never
    causes a catch-up burst.

    Args:
        config: Clock topic, rate, and time scale.
        publish: Called with the simulated time of each tick; returns
            whether the tick was accepted.
        episode_active: Whether an episode is currently running.
        stop: Ends the loop when set; also interrupts pacing waits so
            shutdown is prompt.
        request_new_episode: Called once when ``max_ticks`` accepted
            ticks have been published for the current episode.
        max_ticks: Accepted-tick budget per episode; ``None`` runs the
            clock without requesting episode ends.
        monotonic: Clock used for pacing; defaults to
            :func:`time.perf_counter`. Injectable for tests.
    """
    if monotonic is None:
        monotonic = time.perf_counter

    idle_wait_s = min(
        _MAX_IDLE_WAIT_S, max(_MIN_IDLE_WAIT_S, config.wall_period_s)
    )
    tick = 0
    episode_end_requested = False
    next_deadline: float | None = None

    while not stop.is_set():
        if not episode_active():
            tick = 0
            episode_end_requested = False
            next_deadline = None
            stop.wait(idle_wait_s)
            continue

        if max_ticks is not None and tick >= max_ticks:
            if not episode_end_requested:
                request_new_episode()
                episode_end_requested = True
            stop.wait(idle_wait_s)
            continue

        if publish(tick * config.dt_s):
            tick += 1

        now = monotonic()
        if next_deadline is None:
            next_deadline = now
        next_deadline = max(next_deadline + config.wall_period_s, now)
        remaining = next_deadline - monotonic()
        if remaining > 0.0:
            stop.wait(remaining)
