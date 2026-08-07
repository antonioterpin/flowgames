"""The rules that derive one rate from another, in one place.

Several rates in a run are not chosen independently: a sensor must sample
faster than it publishes, an observer must pull faster than the fastest
topic it measures, and a lifecycle poll must not ride the command loop up
to 100 Hz. Those relationships were written out at each call site, so the
same rule lived in more than one file and could drift apart without
anything noticing -- ``measure_hz = max(2 * rate, 50)`` was already
spelled twice, in the viewer demo's torque config and the dashboard's.

Each rule is a named function here with its reasoning attached, so a
change lands once and every caller inherits it.
"""

from __future__ import annotations

# --- observer pull rate ------------------------------------------------------

# Observer pull-rate headroom over the fastest topic: the environment's
# freshness protocol delivers at most one fresh sample per poll, so the
# measured topic rate is capped by the pull rate; the margin absorbs
# poll-gap jitter.
PULL_HEADROOM = 1.6

# --- sensor sampling ---------------------------------------------------------

# A sensor samples its device faster than it publishes, so a publish is a
# fresh reading rather than a re-read of the same one.
SENSOR_OVERSAMPLE = 2.0

# Floor for that sampling rate: below this the read loop spins so slowly
# that a single slow read shows up as a publish gap.
MIN_MEASURE_HZ = 50.0

# --- lifecycle polling -------------------------------------------------------

# Ceiling on an agent's lifecycle poll. An agent that consumes no
# observations still has to notice a run ending, but at the command rate
# that would issue a get_obs before every action for no reason.
MAX_STATUS_HZ = 10.0


def measure_hz_for(sampling_hz: float) -> float:
    """Device sampling rate for a sensor publishing at ``sampling_hz``.

    Args:
        sampling_hz: The rate the sensor publishes to the bus at.

    Returns:
        The rate the sensor reads its device at: oversampled against the
        publish rate, floored so a slow publisher does not crawl.
    """
    return max(SENSOR_OVERSAMPLE * float(sampling_hz), MIN_MEASURE_HZ)


def status_hz_for(rate_hz: float) -> float:
    """Lifecycle poll rate for an agent commanding at ``rate_hz``.

    Args:
        rate_hz: The agent's command loop rate.

    Returns:
        The command rate, capped at :data:`MAX_STATUS_HZ`.
    """
    return min(float(rate_hz), MAX_STATUS_HZ)


def pull_hz_for(topic_hz: float) -> float:
    """Observer pull rate that can measure a topic published at ``topic_hz``.

    Args:
        topic_hz: The fastest topic rate the observer has to keep true.

    Returns:
        That rate with :data:`PULL_HEADROOM` applied.
    """
    return PULL_HEADROOM * float(topic_hz)
