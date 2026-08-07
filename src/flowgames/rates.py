"""The rules that derive one rate from another, in one place.

A few rates are not chosen independently: an observer must pull faster
than the fastest topic it measures, and a lifecycle poll must not ride a
command loop up to 100 Hz. Each rule is a named function here with its
reasoning attached, so a change lands once and every caller inherits it.

A component's own rates are not here. Those live in the component's
config, which is the same file on hardware and in simulation, so a
device's constraints reach both backends and the only thing a backend
chooses is which implementation reads that config.
"""

from __future__ import annotations

# Observer pull-rate headroom over the fastest topic: the environment's
# freshness protocol delivers at most one fresh sample per poll, so the
# measured topic rate is capped by the pull rate; the margin absorbs
# poll-gap jitter.
PULL_HEADROOM = 1.6

# Trailing window a measured topic rate is averaged over. Long enough
# that one late sample does not swing the badge, short enough that a
# rate which has genuinely dropped shows up while someone is watching.
RATE_WINDOW_S = 4.0

# Browser refresh rate for the viewer and the dashboard. A plot redraw
# is not a measurement, so this only has to look smooth; the observer's
# pull rate is what decides whether the numbers are true.
DEFAULT_UI_HZ = 10.0

# Ceiling on an agent's lifecycle poll. An agent that consumes no
# observations still has to notice a run ending, but at the command rate
# that would issue a get_obs before every action for no reason.
MAX_STATUS_HZ = 10.0


def status_hz_for(command_hz: float) -> float:
    """Lifecycle poll rate for an agent commanding at ``command_hz``.

    Args:
        command_hz: The agent's command loop rate.

    Returns:
        The command rate, capped at :data:`MAX_STATUS_HZ`.
    """
    return min(float(command_hz), MAX_STATUS_HZ)


def pull_hz_for(topic_hz: float) -> float:
    """Observer pull rate that can measure a topic published at ``topic_hz``.

    Args:
        topic_hz: The fastest topic rate the observer has to keep true.

    Returns:
        That rate with :data:`PULL_HEADROOM` applied.
    """
    return PULL_HEADROOM * float(topic_hz)
