"""Episode-relative phase-clock observation helpers."""

from __future__ import annotations

import math

import numpy as np

PHASE_CLOCK_OBS_KEY = "phase_clock"
PHASE_CLOCK_OBS_SHAPE = (2,)


def phase_clock_observation(
    frequency_hz: float, elapsed_s: float
) -> np.ndarray:
    """Return ``[sin(phase), cos(phase)]`` for episode-relative time.

    Args:
        frequency_hz: Frequency of the phase clock in Hertz.
        elapsed_s: Elapsed time in seconds since the start of the episode.

    Returns:
        A numpy array of shape (2,) containing the sine and cosine of the phase.
    """
    phase = 2.0 * math.pi * frequency_hz * elapsed_s
    return np.asarray([math.sin(phase), math.cos(phase)], dtype=np.float32)
