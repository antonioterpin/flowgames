"""Tests for hardware torque sensor (GSV3) communication and timing.

Config validation tests run without hardware. Live device tests are
auto-skipped when no GSV3 sensor is detected.
"""

import time
from collections.abc import Generator
from typing import Any

import numpy as np
import pytest
from serial import SerialException

import flowgames.torque.hw.gsv3 as gsv3
from flowgames.torque.hw import TorqueSensorGSV
from flowgames.torque.torque_sensor import TorqueSensorConfig
from flowgames.usb import UsbSerialPort

# --- Config validation (no hardware) ---


@pytest.mark.parametrize("baudrate", [-1, 10, 115200.5, "9600", None])
def test_gsv_sensor_invalid_baudrate(baudrate: Any) -> None:
    """Invalid baudrate is rejected at config creation time."""
    with pytest.raises(ValueError):
        TorqueSensorConfig.from_config({"baud_rate": baudrate})


@pytest.mark.parametrize("timeout", [-1, 0, "1", None])
def test_gsv_sensor_invalid_timeout(timeout: Any) -> None:
    """Invalid timeout raises ValueError."""
    with pytest.raises(ValueError):
        TorqueSensorConfig.from_config({"port": "tmp", "timeout": timeout})


def test_gsv_sensor_invalid_port() -> None:
    """Initializing with an invalid port raises SerialException."""
    config = TorqueSensorConfig(
        name="name", port="random-port", baud_rate=38400, timeout=1.0
    )
    with pytest.raises(SerialException):
        _ = TorqueSensorGSV(config)


# --- Live device tests ---

# Bounded wait for the first decoded frame in test_read_measurement_type;
# a sensor that never yields a reading must fail, not pass vacuously.
_FIRST_READING_TIMEOUT_S = 2.0
# Two-sided bound on the post-set_zero() mean: |mean| must stay below this
# (a large negative bias is exactly what set_zero() exists to remove).
_MEAN_ABS_TOL = 1e-3


@pytest.fixture(scope="session")
def gsv_sensor_connection() -> Generator[TorqueSensorGSV, Any, Any]:
    """Provides a TorqueSensorGSV connection if a sensor is detected.

    Session-scoped: opening the serial connection is expensive, so it is
    shared. Per-test lifecycle (start/stop) is handled by ``gsv_sensor``.
    """
    ports = TorqueSensorGSV.detect_port()
    if not ports:
        pytest.skip("No GSV3 sensor detected.")
    config = TorqueSensorConfig(name="gsv_sensor", port=ports[0])
    try:
        sensor = TorqueSensorGSV(config)
    except SerialException as e:
        pytest.skip(f"GSV3 detected on {ports[0]} but could not be opened: {e}")
    try:
        yield sensor
    finally:
        sensor.stop()


@pytest.fixture
def gsv_sensor(
    gsv_sensor_connection: TorqueSensorGSV,
) -> Generator[TorqueSensorGSV, Any, Any]:
    """Hands the shared sensor to each test in a known (stopped) state.

    Stopping before and after every test removes the dependence on
    collection order: a test that starts the sensor (or fails mid-way)
    cannot change the precondition of the next one.
    """
    gsv_sensor_connection.stop()
    yield gsv_sensor_connection
    gsv_sensor_connection.stop()


def test_sensor_start(gsv_sensor: TorqueSensorGSV) -> None:
    """sensor.start() runs without exception."""
    gsv_sensor.start()


def test_sensor_stop(gsv_sensor: TorqueSensorGSV) -> None:
    """sensor.stop() runs without exception."""
    gsv_sensor.stop()


def test_sensor_set_zero(gsv_sensor: TorqueSensorGSV) -> None:
    """set_zero() executes without error."""
    gsv_sensor.set_zero()


@pytest.mark.parametrize("rate", [1, 10, 50, 100, 500, 1000])
def test_set_datarate_valid(gsv_sensor: TorqueSensorGSV, rate: int) -> None:
    """Valid datarates are accepted."""
    gsv_sensor.set_datarate(rate)


@pytest.mark.parametrize("rate", [0, -1, 2, 25, 38400, "fast", None])
def test_set_datarate_invalid(gsv_sensor: TorqueSensorGSV, rate: Any) -> None:
    """Invalid datarates raise ValueError."""
    with pytest.raises(ValueError):
        gsv_sensor.set_datarate(rate)


@pytest.mark.parametrize("rate", [10, 100, 1000])
def test_get_datarate(gsv_sensor: TorqueSensorGSV, rate: int) -> None:
    """get_datarate() matches what was set."""
    gsv_sensor.set_datarate(rate)
    returned = gsv_sensor.get_datarate()
    assert returned == str(rate), f"Expected {rate}, got {returned}"


def test_read_measurement_type(
    gsv_sensor: TorqueSensorGSV,
) -> None:
    """read_measurement() yields a float once the sensor is started.

    ``None`` is a legal transient (no frame decoded yet), so poll with a
    bounded deadline for the first real reading; a sensor that never
    produces one fails here instead of passing vacuously.
    """
    gsv_sensor.set_zero()
    gsv_sensor.start()
    deadline = time.perf_counter() + _FIRST_READING_TIMEOUT_S
    reading = None
    while reading is None and time.perf_counter() < deadline:
        reading = gsv_sensor.read_measurement()
    gsv_sensor.stop()
    assert reading is not None, (
        "read_measurement() never yielded a measurement within "
        f"{_FIRST_READING_TIMEOUT_S}s of start()."
    )
    assert isinstance(
        reading, float
    ), f"read_measurement() must return a float, got {type(reading).__name__}."


@pytest.mark.parametrize("datarate", [10, 100, 1000])
def test_gsv_sensor_data_collection(
    gsv_sensor: TorqueSensorGSV, datarate: int
) -> None:
    """Sensor collects data at the expected rate with low NaN and ~0 mean."""
    gsv_sensor.set_datarate(datarate)
    gsv_sensor.set_zero()
    gsv_sensor.start()

    duration_s = 5
    n_samples = datarate * duration_s
    data = np.zeros(n_samples)
    t = time.perf_counter()
    for i in range(n_samples):
        meas = gsv_sensor.read_measurement()
        data[i] = np.nan if meas is None else meas
    elapsed = time.perf_counter() - t
    expected_time = n_samples / datarate
    gsv_sensor.stop()

    assert np.sum(np.isnan(data)) < 0.05 * n_samples, "Too many NaNs."
    mean_torque = float(np.nanmean(data))
    assert abs(mean_torque) < _MEAN_ABS_TOL, (
        f"Mean torque over {duration_s}s after set_zero() is "
        f"{mean_torque:.6f}, outside +/-{_MEAN_ABS_TOL} of zero."
    )
    assert (
        abs(elapsed - expected_time) < 0.2 * expected_time
    ), f"Elapsed {elapsed:.2f}s deviates >20% from {expected_time:.2f}s."


# --- Static method test (no hardware) ---


def test_convert_meas_frame_to_meas_value() -> None:
    """_convert_meas_frame_to_meas_value converts frames correctly."""
    assert (
        TorqueSensorGSV._convert_meas_frame_to_meas_value(b"\x00\x00") == -1.0
    )
    assert TorqueSensorGSV._convert_meas_frame_to_meas_value(b"\x80\x00") == 0.0
    assert (
        abs(
            TorqueSensorGSV._convert_meas_frame_to_meas_value(b"\xff\xff")
            - 0.999969482421875
        )
        < 1e-6
    )


# --- Serial-number port resolution (no hardware; USB layer mocked) ---


def _fake_gsv_ports(**_kwargs: Any) -> list[UsbSerialPort]:
    """Two amplifiers, each with a data (iface 0) and a second interface."""
    return [
        UsbSerialPort(
            "/dev/ttyUSB0", 0x0403, 0x6010, "25456341", "1-1:0", "GSV"
        ),
        UsbSerialPort(
            "/dev/ttyUSB1", 0x0403, 0x6010, "25456341", "1-1:1", "GSV"
        ),
        UsbSerialPort(
            "/dev/ttyUSB3", 0x0403, 0x6010, "24364234", "1-2:0", "GSV"
        ),
        UsbSerialPort(
            "/dev/ttyUSB4", 0x0403, 0x6010, "24364234", "1-2:1", "GSV"
        ),
    ]


def test_data_port_for_serial_resolves_interface_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each serial resolves to its amplifier's interface-0 data port."""
    monkeypatch.setattr(gsv3, "list_usb_serial_ports", _fake_gsv_ports)
    assert TorqueSensorGSV.data_port_for_serial("25456341") == "/dev/ttyUSB0"
    assert TorqueSensorGSV.data_port_for_serial("24364234") == "/dev/ttyUSB3"


def test_data_port_for_serial_unknown_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unconnected serial raises with the connected serials listed."""
    monkeypatch.setattr(gsv3, "list_usb_serial_ports", _fake_gsv_ports)
    with pytest.raises(RuntimeError, match="99999999"):
        TorqueSensorGSV.data_port_for_serial("99999999")
