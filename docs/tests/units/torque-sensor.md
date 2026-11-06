# Torque Sensor Tests

`tests/units/torque/` mirrors `src/flowgames/torque/`: the pieces shared
by every backend and the generic measurement simulator sit at the top level.
GSV-3 configuration and hardware tests live under `gsv3/`.

| File / Folder | What it tests |
|---|---|
| `gsv3/test_torque_sensor_config.py` | `TorqueSensorConfig` validation -- baud rate and timeout rejection at config-creation time, for every backend |
| `test_torque_factory.py` | `get_torque_sensor` dispatch on `RUN_ON_HARDWARE`: the simulated sensor off hardware, the GSV-3 driver on it (stubbed so no port is opened), a fresh instance per call, and the abstract surface the publisher binds to |
| `test_torque_publisher.py` | `TorquePublisher` behavior: filter application and publishing |
| `test_torque_launcher.py` | Launcher configuration validation and bounded recovery after an injected multi-period stall, without replaying missed torque samples. `parse_torque_config` warns naming a typo'd key; launcher-level and declared injected keys stay silent. |
| `gsv3/hw/` | GSV3 driver: frame decoding, serial-number port resolution, serial communication, datarate, data collection timing |
| `test_torque_sensor_sim.py` | `TorqueSensorSim`: sinusoid generation, datarate setting and rejection, time reset on zeroing, measurement type, time-varying output, and `avg_torque` injection |
| `test_torque_read_loop.py` | `TorquePublisher._read_loop`'s read -> filter -> store composition: a successful read lands filtered in `get_torque` and sets the first-measurement event, a raising sensor warns and stores nothing, and `get_torque` refuses to answer before the first measurement |

**Note:** the live-device tests in `gsv3/hw/test_gsv3.py` command a GSV3
sensor connected via USB/serial. Everything under `tests/units/torque/gsv3/hw/`
is auto-marked `live_hw` and skipped unless `FLOWGAMES_RUN_HW_TESTS=1` is
set or `-m live_hw` is selected.
