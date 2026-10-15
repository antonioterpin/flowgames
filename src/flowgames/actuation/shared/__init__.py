"""Code shared by the actuator backends.

``trajectory`` holds the online trajectory generator: the hardware drivers
and their simulated twins use it to keep a setpoint within velocity and
acceleration limits.
"""

from .trajectory import MotionLimits, MotionState, step

__all__ = ["MotionLimits", "MotionState", "step"]
