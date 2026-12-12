"""Independent bounded PI channels with conditional-integration anti-windup."""

import numpy as np
from numpy.typing import ArrayLike

from .config import Controller


class PI:
    """Integrate local velocity errors while respecting acceleration bounds."""

    def __init__(
        self, config: Controller, cadence: float, measurement: ArrayLike
    ) -> None:
        """Initialize one zero integral per actuator."""
        self.config, self.cadence = config, cadence
        self.integral = np.zeros_like(measurement, dtype=float)

    def command(self, measurement: ArrayLike) -> np.ndarray:
        """Reject integral updates that drive saturated commands farther out."""
        error = np.asarray(measurement, dtype=float)
        if error.shape != self.integral.shape or not np.isfinite(error).all():
            raise ValueError("Each actuator needs one finite velocity error")
        c = self.config
        candidate = self.integral - c.ki * self.cadence * error
        raw = -c.kp * error + candidate
        output = np.clip(raw, -c.max_acceleration, c.max_acceleration)
        self.integral = np.where(
            (raw - output) * error >= 0, candidate, self.integral
        )
        return output
