"""Check camera acquisition, illumination, and port discovery.

Importing the camera driver requires the optional vendor acquisition SDK.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import numpy as np
import pytest

from flowgames.vision.camera import TriggeredCameraConfig

if TYPE_CHECKING:
    from flowgames.vision.optolution.hw.camera import OptolutionCamera

optolution = pytest.importorskip("flowgames.vision.optolution.hw.camera")


def _triggered_cfg(**overrides: object) -> TriggeredCameraConfig:
    """A valid TriggeredCameraConfig with the given overrides."""
    return TriggeredCameraConfig.from_config(
        {"camera_model": "optolution", **overrides}
    )


def test_build_laser_none_when_not_triggered() -> None:
    """Free-run (non-triggered) acquisition creates no laser at all."""
    cfg = _triggered_cfg(triggered_mode=False)
    assert (
        optolution.OptolutionCamera._build_laser(cfg) is None
    ), "Free-run acquisition must build no laser at all."


def test_build_laser_created_in_triggered_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A triggered camera builds its laser from the config."""
    built: list[tuple] = []

    class FakeLaser:
        def __init__(self, port: str, name: str, baud: int) -> None:
            built.append((port, name, baud))

    monkeypatch.setattr(optolution, "Laser", FakeLaser)
    cfg = _triggered_cfg(
        triggered_mode=True,
        laser_port="/dev/ttyUSB7",
        laser_name="L",
        laser_baud_rate=9600,
    )
    assert (
        optolution.OptolutionCamera._build_laser(cfg) is not None
    ), "A triggered camera must build its laser."
    assert built == [
        ("/dev/ttyUSB7", "L", 9600)
    ], f"The laser must be built from the config, got {built}"


def test_build_laser_uses_detected_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_laser_port resolves the port via Laser.detect_port()."""
    used: list[str] = []

    class FakeLaser:
        def __init__(self, port: str, *_: object) -> None:
            used.append(port)

        @classmethod
        def detect_port(cls) -> list[str]:
            return ["/dev/ttyUSBX"]

    monkeypatch.setattr(optolution, "Laser", FakeLaser)
    optolution.OptolutionCamera._build_laser(
        _triggered_cfg(
            triggered_mode=True, detect_laser_port=True, laser_port="/dev/wrong"
        )
    )
    assert used == [
        "/dev/ttyUSBX"
    ], f"detect_laser_port must resolve the port, got {used}"


def test_build_laser_raises_when_none_detected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """detect_laser_port with no laser present raises."""

    class FakeLaser:
        def __init__(self, *_: object) -> None: ...

        @classmethod
        def detect_port(cls) -> list[str]:
            return []

    monkeypatch.setattr(optolution, "Laser", FakeLaser)
    with pytest.raises(RuntimeError, match="no laser was detected"):
        optolution.OptolutionCamera._build_laser(
            _triggered_cfg(triggered_mode=True, detect_laser_port=True)
        )


def test_set_pixel_format_logs_available_values_after_sdk_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejected format reports both the error and available alternatives."""

    class FakeGenicamError(Exception):
        """Stand-in for the vendor SDK exception."""

    logger = MagicMock()
    camera = object.__new__(optolution.OptolutionCamera)
    camera.camera = SimpleNamespace(
        PixelFormat=SimpleNamespace(
            SetValue=MagicMock(side_effect=FakeGenicamError("unsupported")),
            GetAvailableValues=MagicMock(return_value=["Mono8"]),
        )
    )
    camera._summary_logger = logger
    monkeypatch.setattr(
        optolution,
        "genicam",
        SimpleNamespace(GenericException=FakeGenicamError),
    )

    camera.set_pixel_format("RGB8")

    assert logger.error.call_args_list[-1].args[0] == (
        "Available pixel formats: ['Mono8']"
    ), "The recovery log must name the formats accepted by the camera."


ATTACHED = [("daA1920-160um", "40304517"), ("daA1440-220um", "40666719")]


def test_select_camera_matches_model_or_serial() -> None:
    """A model name or a serial picks one camera out of several."""
    assert (
        optolution.select_camera(ATTACHED, "daA1440-220um") == 1
    ), "A model name must select that model."
    assert (
        optolution.select_camera(ATTACHED, 40304517) == 0
    ), "A serial read by YAML as an int must still match."
    assert (
        optolution.select_camera(ATTACHED, None) == 0
    ), "No selector must keep opening the first camera listed."


def test_select_camera_refuses_a_missing_camera() -> None:
    """A wrong camera streams happily, so a missing one must not start."""
    with pytest.raises(LookupError, match="daA1920-160um"):
        optolution.select_camera(ATTACHED[:1], "daA1440-220um")
    with pytest.raises(LookupError, match="No camera"):
        optolution.select_camera([], None)


# 60 fps with the driver's exposure formula: the frame period less 44 us.
PERIOD_US = 1e6 / 60
EXPOSURE_US = 16622


def test_led_pulses_straddle_the_frame_boundary_like_the_laser() -> None:
    """Flash A closes frame A; flash B follows laser_interf later in B."""
    timer1, timer2 = optolution.led_timer_delays_us(
        EXPOSURE_US, PERIOD_US, interf_us=2500, pulse_us=1000
    )
    assert timer1 == EXPOSURE_US - 1000, "Flash A must end as frame A closes."
    assert timer2 - timer1 == 2500, "The pulses must be laser_interf apart."
    assert timer2 >= PERIOD_US, "Flash B must fall inside frame B."


@pytest.mark.parametrize("interf_us", [1000, 20000])
def test_led_pulses_outside_their_frames_are_rejected(interf_us: int) -> None:
    """A separation that moves flash B out of frame B is refused."""
    with pytest.raises(ValueError, match="laser_interf"):
        optolution.led_timer_delays_us(
            EXPOSURE_US, PERIOD_US, interf_us=interf_us, pulse_us=1000
        )


class _Node:
    """One GenICam node of the fake camera; writes land in its log."""

    Min, Max, Inc = 0, 4096, 4

    def __init__(self, log: list, name: str, value: object = 0) -> None:
        self._log, self._name, self._value = log, name, value

    @property
    def Value(self) -> object:  # noqa: N802 - the SDK's node property
        return self._value

    @Value.setter
    def Value(self, value: object) -> None:  # noqa: N802 - SDK name
        self.SetValue(value)

    def SetValue(self, value: object) -> None:  # noqa: N802 - SDK name
        self._log.append((self._name, value))
        self._value = value

    def GetValue(self) -> object:  # noqa: N802 - SDK name
        return self._value

    def Execute(self) -> None:  # noqa: N802 - SDK name
        self._log.append((self._name, "Execute"))


class _FakeCamera:
    """Records every node write and call in order."""

    def __init__(self, model: str) -> None:
        self.log: list = []
        self._nodes = {"ResultingFrameRate": _Node(self.log, "", 60.0)}
        self.model = model

    def __getattr__(self, name: str) -> _Node:
        return self._nodes.setdefault(name, _Node(self.log, name))

    def GetNodeMap(self) -> SimpleNamespace:  # noqa: N802 - SDK name
        return SimpleNamespace(GetNode=lambda _name: None)

    def GetDeviceInfo(self) -> SimpleNamespace:  # noqa: N802 - SDK name
        return SimpleNamespace(GetModelName=lambda: self.model)

    def Open(self) -> None:  # noqa: N802 - SDK name
        self.log.append(("Open", None))

    def StartGrabbing(self) -> None:  # noqa: N802 - SDK name
        self.log.append(("StartGrabbing", None))

    def RetrieveResult(  # noqa: N802 - SDK name
        self, _timeout: int, _handling: object
    ) -> SimpleNamespace:
        self.log.append(("RetrieveResult", None))
        return SimpleNamespace(
            Release=lambda: self.log.append(("Release", None))
        )


def _open(
    monkeypatch: pytest.MonkeyPatch, **overrides: object
) -> tuple[OptolutionCamera, _FakeCamera]:
    """Construct the driver over fake attached cameras."""
    infos = [
        SimpleNamespace(
            GetModelName=lambda m=m: m, GetSerialNumber=lambda s=s: s
        )
        for m, s in ATTACHED
    ]
    opened: list[_FakeCamera] = []

    def instant_camera(info: SimpleNamespace) -> _FakeCamera:
        opened.append(_FakeCamera(info.GetModelName()))
        return opened[-1]

    factory = SimpleNamespace(
        EnumerateDevices=lambda: infos, CreateDevice=lambda info: info
    )
    monkeypatch.setattr(
        optolution,
        "pylon",
        SimpleNamespace(
            TlFactory=SimpleNamespace(GetInstance=lambda: factory),
            InstantCamera=instant_camera,
            TimeoutHandling_ThrowException=None,
        ),
    )
    config = _triggered_cfg(
        frame_rate=60,
        image_width=1156,
        image_height=904,
        offset_x=172,
        offset_y=168,
        **overrides,
    )
    return optolution.OptolutionCamera(config), opened[-1]


def test_led_camera_fires_the_led_from_its_own_timers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counter1 halves the frames; Timer1/Timer2 drive Line1/Line2."""
    camera, fake = _open(
        monkeypatch,
        triggered_mode=False,
        illumination="led",
        camera_id="40666719",
        laser_interf=2500,
        led_pulse_us=1000,
    )
    assert fake.model == "daA1440-220um", "camera_id must pick the camera."
    assert camera.laser is None, "The LED needs no laser."
    timer1 = EXPOSURE_US - 1000
    expected = [
        ("CounterSelector", "Counter1"),
        ("CounterEventSource", "ExposureStart"),
        ("CounterTriggerSource", "Off"),
        ("CounterDuration", 2),
        ("CounterResetSource", "Counter1End"),
        ("TimerSelector", "Timer1"),
        ("TimerTriggerSource", "Counter1Active"),
        ("TimerDuration", 1000),
        ("TimerDelay", timer1),
        ("TimerSelector", "Timer2"),
        ("TimerTriggerSource", "Counter1Active"),
        ("TimerDuration", 1000),
        ("TimerDelay", timer1 + 2500),
        ("LineSelector", "Line1"),
        ("LineMode", "Output"),
        ("LineSource", "Timer1Active"),
        ("LineSelector", "Line2"),
        ("LineMode", "Output"),
        ("LineSource", "Timer2Active"),
    ]
    start = fake.log.index(expected[0])
    assert (
        fake.log[start : start + len(expected)] == expected
    ), f"The flash sync must be configured in order, got {fake.log[start:]}"
    assert (
        "StartGrabbing",
        None,
    ) not in fake.log, "Frames must not stream before start()."

    fake.log.clear()
    camera.start()
    assert fake.log == [
        ("CounterSelector", "Counter1"),
        ("CounterResetSource", "SoftwareSignal1"),
        ("SoftwareSignalSelector", "SoftwareSignal1"),
        ("SoftwareSignalPulse", "Execute"),
        ("CounterResetSource", "Counter1End"),
        ("StartGrabbing", None),
        ("RetrieveResult", None),
        ("Release", None),
    ], f"start() must open the stream on frame A, got {fake.log}"


def test_laser_camera_streams_on_construction_without_led_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The laser path is unchanged: no timers, grabbing starts at once."""
    _, fake = _open(monkeypatch, triggered_mode=False)
    assert fake.model == "daA1920-160um", "No camera_id opens the first one."
    names = {name for name, _ in fake.log}
    assert (
        "StartGrabbing" in names
    ), "The laser camera must stream on construction."
    assert not names & {
        "TimerSelector",
        "LineSource",
        "Gain",
    }, "Without gain or LED settings the camera must be left as it is."


def test_configured_gain_is_applied(monkeypatch: pytest.MonkeyPatch) -> None:
    """A gain from local.yaml is written to the camera, in dB."""
    _, fake = _open(monkeypatch, triggered_mode=False, gain=6.5)
    assert (
        "Gain",
        6.5,
    ) in fake.log, f"The configured gain must reach the camera: {fake.log}"


def test_gain_outside_the_camera_range_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gain the camera cannot take stops the start, naming its range."""
    with pytest.raises(ValueError, match="gain 5000"):
        _open(monkeypatch, triggered_mode=False, gain=5000)


@pytest.fixture
def grabbing_camera() -> tuple[OptolutionCamera, MagicMock, MagicMock]:
    """Provide a camera with a fake device and a successful 16-bit frame."""
    camera = optolution.OptolutionCamera.__new__(optolution.OptolutionCamera)
    camera.camera = device = MagicMock()
    camera.rectify = MagicMock(return_value=np.array([[42]], dtype=np.uint8))
    camera._episodic_logger = MagicMock()
    device.IsGrabbing.return_value = True
    result = device.RetrieveResult.return_value
    result.GrabSucceeded.return_value = True
    result.Array = np.array([[1025]], dtype=np.uint16)
    result.TimeStamp = 123456
    result.BlockID = 17
    return camera, device, result


def test_grab_raw_frame_returns_owned_sensor_data_and_metadata(
    grabbing_camera: tuple[OptolutionCamera, MagicMock, MagicMock],
) -> None:
    """Raw grabs retain native pixels and metadata after buffer release."""
    camera, device, result = grabbing_camera
    frame = camera.grab_raw_frame(timeout=3000)
    assert frame is not None, "A successful SDK grab must return a frame."
    image, timestamp, block_id = frame
    result.Array.fill(0)
    assert (
        image.dtype == np.uint16
    ), "Raw pixels must retain their native dtype."
    assert image.tolist() == [[1025]], "Raw pixels must outlive the SDK buffer."
    assert (timestamp, block_id) == (
        123456,
        17,
    ), "Metadata must match the grab."
    device.RetrieveResult.assert_called_once_with(
        3000, optolution.pylon.TimeoutHandling_ThrowException
    )
    result.Release.assert_called_once_with()


def test_grab_image_still_rectifies_uint8_pixels(
    grabbing_camera: tuple[OptolutionCamera, MagicMock, MagicMock],
) -> None:
    """The existing image API keeps its conversion and rectification."""
    camera, device, result = grabbing_camera
    image = camera.grab_image()
    assert image is not None, "A successful grab must return a rectified image."
    np.testing.assert_array_equal(image, [[42]])
    rectify = camera.rectify
    assert isinstance(
        rectify, MagicMock
    ), "The fixture must spy on rectification."
    pixels = rectify.call_args.args[0]
    assert pixels.dtype == np.uint8, "Rectification must receive 8-bit pixels."
    np.testing.assert_array_equal(pixels, [[1]])
    device.RetrieveResult.assert_called_once_with(
        10000, optolution.pylon.TimeoutHandling_ThrowException
    )
    result.Release.assert_called_once_with()


def test_grab_image_releases_failed_result(
    grabbing_camera: tuple[OptolutionCamera, MagicMock, MagicMock],
) -> None:
    """An unsuccessful grab releases the result and returns None."""
    camera, _, result = grabbing_camera
    result.GrabSucceeded.return_value = False
    assert camera.grab_image() is None, "A failed grab must return no image."
    result.Release.assert_called_once_with()


def test_grab_raw_frame_propagates_retrieval_timeout(
    grabbing_camera: tuple[OptolutionCamera, MagicMock, MagicMock],
) -> None:
    """A retrieval timeout reaches the caller."""
    camera, device, _ = grabbing_camera
    device.RetrieveResult.side_effect = TimeoutError("frame timed out")
    with pytest.raises(TimeoutError, match="frame timed out"):
        camera.grab_raw_frame()


def test_grab_raw_frame_requires_active_acquisition(
    grabbing_camera: tuple[OptolutionCamera, MagicMock, MagicMock],
) -> None:
    """An inactive device fails before attempting to retrieve a result."""
    camera, device, _ = grabbing_camera
    device.IsGrabbing.return_value = False
    with pytest.raises(RuntimeError, match="Camera is not grabbing"):
        camera.grab_raw_frame()
    device.RetrieveResult.assert_not_called()
