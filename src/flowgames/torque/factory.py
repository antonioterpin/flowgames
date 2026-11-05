"""Factory for constructing the active torque sensor implementation."""

from flowgames.settings import RUN_ON_HARDWARE
from flowgames.torque.gsv3.hw.sensor import TorqueSensorGSV
from flowgames.torque.gsv3.sim.sensor import TorqueSensorSim
from flowgames.torque.torque_sensor import TorqueSensor, TorqueSensorConfig


def get_torque_sensor(config: TorqueSensorConfig) -> TorqueSensor:
    """Construct the torque sensor for the current environment.

    Returns the hardware GSV-3 sensor when running on hardware, otherwise
    the simulated sensor. A fresh instance is created on every call.

    Args:
        config: The configuration for the torque sensor.

    Returns:
        TorqueSensor: The hardware or simulated torque sensor.
    """
    if RUN_ON_HARDWARE:
        return TorqueSensorGSV(config)
    return TorqueSensorSim(config)
