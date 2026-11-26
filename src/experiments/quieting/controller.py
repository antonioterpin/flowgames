"""Bounded PID feedback for the quieting actor."""

import numpy as np
from numpy.typing import NDArray

from .config import Controller


class PID:
    """Independent PID channels with derivative filtering and anti-windup."""

    def __init__(
        self,
        config: Controller,
        cadence: float,
        measurement: NDArray[np.floating],
    ) -> None:
        """Initialize derivative memory from the first completed pair.

        Args:
            config: Gains and acceleration limits.
            cadence: Command update period.
            measurement: First observed coefficient errors.
        """
        self.config, self.cadence = config, cadence
        self.previous = np.asarray(measurement, dtype=float)
        self.integral = np.zeros_like(self.previous)
        self.derivative = np.zeros_like(self.previous)
        self.bounds = np.asarray(config.limits(len(self.previous)))
        self.kp = np.full_like(self.previous, config.kp)
        self.kd = np.full_like(self.previous, config.kd)
        if config.local_kp is not None:
            self.kp[1:] = config.local_kp
        if config.local_kd is not None:
            self.kd[1:] = config.local_kd

    def command(self, measurement: NDArray[np.floating]) -> NDArray[np.float64]:
        """Compute the next bounded command from completed-pair feedback.

        Args:
            measurement: Broad and correction-channel velocity errors.

        Returns:
            Bounded physical acceleration commands.
        """
        c, h = self.config, self.cadence
        self.derivative += (
            h
            / (c.derivative_tau + h)
            * ((measurement - self.previous) / h - self.derivative)
        )
        self.previous = np.asarray(measurement, dtype=float)
        candidate = self.integral - c.ki * h * measurement
        raw = -self.kp * measurement + candidate - self.kd * self.derivative
        output = np.clip(raw, -self.bounds, self.bounds)
        self.integral = np.where(
            (raw == output) | ((raw - output) * measurement >= 0),
            candidate,
            self.integral,
        )
        return output
