# Torque Sensor Tests

`tests/units/torque/` mirrors `src/flowgames/torque/`: the pieces shared
by every backend sit at the top level, the backend-specific ones in
`hw/` and `sim/`.

| File / Folder | What it tests |
|---|---|
| `test_torque_sensor_config.py` | `TorqueSensorConfig` validation — baud rate and timeout rejection at config-creation time, for every backend |
| `test_torque_factory.py` | `get_torque_sensor` dispatch on `RUN_ON_HARDWARE`: the simulated sensor off hardware, the GSV-3 driver on it (stubbed so no port is opened), a fresh instance per call, and the abstract surface the publisher binds to |
| `test_torque_publisher.py` | `TorquePublisher` behavior: filter application and publishing |
| `test_torque_launcher.py` | Launcher configuration validation and bounded 10 Hz recovery after an injected multi-period stall, without replaying missed torque samples. |
| `hw/` | GSV3 driver: frame decoding, serial-number port resolution, serial communication, datarate, data collection timing |
| `sim/` | Simulated sinusoid sensor and the sensor read loop |

**Note:** the live-device tests in `hw/test_gsv3.py` command a GSV3
sensor connected via USB/serial. Everything under `tests/units/torque/hw/`
is auto-marked `live_hw` and skipped unless `FLOWGAMES_RUN_HW_TESTS=1` is
set or `-m live_hw` is selected.
