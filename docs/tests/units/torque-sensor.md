# Torque Sensor Tests

| Folder | What it tests |
|---|---|
| `hw/` | GSV3 hardware sensor: config validation, serial communication, datarate, data collection timing |
| `sim/` | Simulated sinusoid sensor, TorquePublisher behavior, launcher validation |

**Note:** `hw/test_torque_sensor_hw.py` requires GSV3 torque sensor connected via USB/serial. Skipped automatically when unavailable.
