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
        self.integral = np.zeros(2)
        self.derivative = np.zeros(2)

    def command(self, measurement: NDArray[np.floating]) -> NDArray[np.float64]:
        """Compute the next bounded command from completed-pair feedback.

        Args:
            measurement: Broad/fine coefficient errors.

        Returns:
            Two physical acceleration commands.
        """
        c, h = self.config, self.cadence
        self.derivative += (
            h
            / (c.derivative_tau + h)
            * ((measurement - self.previous) / h - self.derivative)
        )
        self.previous = np.asarray(measurement, dtype=float)
        candidate = self.integral - c.ki * h * measurement
        raw = -c.kp * measurement + candidate - c.kd * self.derivative
        output = np.clip(raw, -np.asarray(c.bounds), c.bounds)
        self.integral = np.where(
            (raw == output) | ((raw - output) * measurement >= 0),
            candidate,
            self.integral,
        )
        return output
