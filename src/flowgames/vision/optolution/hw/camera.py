"""Camera class for grabbing images from the PIV camera."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

import numpy as np
from pypylon import genicam, pylon

from flowgames.vision.camera import Camera, TriggeredCameraConfig
from flowgames.vision.optolution.hw.laser import Laser, LaserStatus
from flowgames.vision.utils import rectify_image


def select_camera(
    cameras: Sequence[tuple[str, str]], selector: str | int | None
) -> int:
    """Index of the camera to open among the attached ones.

    Ported from the PIV toolchain's ``cwc.hardware.camera.select_camera``:
    a wrong camera streams fine at the wrong resolution and scale, so a
    selector that matches nothing raises instead of falling back.

    Args:
        cameras: (model name, serial number) of each attached camera.
        selector: A model name or a serial (YAML reads a bare serial as an
            int); None opens the first camera listed.

    Returns:
        The index into ``cameras``.

    Raises:
        LookupError: If no camera is attached or none matches.
    """
    if not cameras:
        raise LookupError("No camera found.")
    if selector is None:
        return 0
    wanted = str(selector).strip()
    for index, (model, serial) in enumerate(cameras):
        if wanted in (str(model), str(serial)):
            return index
    attached = ", ".join(
        f"{model} (serial {serial})" for model, serial in cameras
    )
    raise LookupError(
        f"No attached camera matches camera_id {wanted!r}. "
        f"Attached: {attached}."
    )


def led_timer_delays_us(
    exposure_us: float, period_us: float, interf_us: int, pulse_us: int
) -> tuple[float, float]:
    """Timer1 and Timer2 delays that fire the LED where the laser fired.

    Both timers start on frame A's exposure start. Flash A ends as frame A's
    exposure closes, as in the PIV toolchain's ``timer1_delay_us``; flash B
    follows ``interf_us`` later, the laser's pulse separation.

    Args:
        exposure_us: Exposure time of every frame.
        period_us: Frame period the camera actually runs at.
        interf_us: Start-to-start separation of the two pulses.
        pulse_us: Length of each pulse.

    Returns:
        Timer1 and Timer2 delays in microseconds.

    Raises:
        ValueError: If flash A or flash B would fall outside its frame.
    """
    timer1 = exposure_us - pulse_us
    timer2 = timer1 + interf_us
    if (
        timer1 < 0
        or timer2 < period_us
        or timer2 + pulse_us > (period_us + exposure_us)
    ):
        low = pulse_us + period_us - exposure_us
        raise ValueError(
            f"laser_interf {interf_us} us puts an LED pulse outside its "
            f"frame; with {pulse_us} us pulses it must be at least "
            f"{low:.0f} us and keep flash B inside frame B."
        )
    return timer1, timer2


class OptolutionCamera(Camera):
    """A class for grabbing images from the PIV camera."""

    hw: bool = True

    pixel_formats_data: ClassVar[dict[str, dict]] = {
        "Mono8": {
            "blind_time": 44,
            "cam_delay": 17,
            "min_allowed_interframe": 62,
        },
        "Mono12": {
            "blind_time": 96,
            "cam_delay": 32,
            "min_allowed_interframe": 128,
        },
    }
    available_frame_rates: ClassVar[list[int]] = [
        1,
        25,
        50,
        60,
        80,
        100,
        160,
        200,
    ]

    # The vendor SDK requires a strictly ordered, stateful initialization
    # sequence; keeping it linear makes partial hardware setup auditable.
    def _validated_homography(
        self, config: TriggeredCameraConfig
    ) -> np.ndarray | None:
        """Check the settings the SDK cannot reject itself.

        Args:
            config: The camera configuration to validate.

        Returns:
            The homography as an array, or None when none was configured.

        Raises:
            ValueError: If the frame rate, pixel format or
                homography is outside what this camera accepts.
        """
        if config.frame_rate not in self.available_frame_rates:
            raise ValueError(
                f"Invalid frame rate. Must be in {self.available_frame_rates}"
            )
        if (
            not isinstance(config.pixel_format, str)
            or config.pixel_format not in self.pixel_formats_data
        ):
            raise ValueError(
                "Invalid pixel format. Choices:"
                f" {self.pixel_formats_data.keys()}"
            )
        if config.homography is None:
            return None
        try:
            return np.array(config.homography)
        except Exception as err:
            raise ValueError("Invalid homography matrix.") from err

    def _configure_acquisition(
        self, frame_rate: float, triggered_mode: bool
    ) -> None:
        """Put the camera in trigger or free-run mode.

        Args:
            frame_rate: Frames per second requested for free-run acquisition.
            triggered_mode: Whether an external line drives frame starts.
        """
        if triggered_mode:
            self._summary_logger.info("Camera configured in trigger mode.")
            self.camera.AcquisitionFrameRateEnable.Value = False
            self.camera.TriggerSource.Value = "Line2"
            self.camera.TriggerSelector.Value = "FrameStart"
            self.camera.TriggerMode.Value = "On"
            self.camera.ExposureMode.Value = "Timed"
        else:
            self._summary_logger.info("Camera configured in free run mode.")
            self.camera.AcquisitionFrameRateEnable.Value = True
            self.camera.AcquisitionFrameRate.Value = frame_rate

    def _configure_geometry(self, config: TriggeredCameraConfig) -> None:
        """Apply exact saved geometry; never round a calibrated ROI."""
        for name in ("CenterX", "CenterY"):
            try:
                node = self.camera.GetNodeMap().GetNode(name)
            except genicam.LogicalErrorException:
                continue
            if node is not None and genicam.IsWritable(node):
                node.SetValue(False)
        for name in ("OffsetX", "OffsetY"):
            node = getattr(self.camera, name)
            node.SetValue(node.Min)
        self.roi_constraints = {}
        for name in ("Width", "Height"):
            node = getattr(self.camera, name)
            self.roi_constraints[name] = (node.Min, node.Max, node.Inc)
            node.SetValue(node.Min)
        for name in ("OffsetX", "OffsetY"):
            node = getattr(self.camera, name)
            self.roi_constraints[name] = (node.Min, node.Max, node.Inc)
        values = {
            "Width": config.image_width or self.roi_constraints["Width"][1],
            "Height": config.image_height or self.roi_constraints["Height"][1],
            "OffsetX": config.offset_x,
            "OffsetY": config.offset_y,
        }
        for name, requested in values.items():
            value = requested
            node = getattr(self.camera, name)
            if value is None:
                size_name = "Width" if name == "OffsetX" else "Height"
                center = (
                    self.roi_constraints[size_name][1] - values[size_name]
                ) // 2
                value = node.Min + ((center - node.Min) // node.Inc) * node.Inc
                values[name] = value
            if (
                not node.Min <= value <= node.Max
                or (value - node.Min) % node.Inc
            ):
                raise ValueError(f"Invalid camera ROI {name}: {value}.")
            node.SetValue(value)
        for name, value in values.items():
            if getattr(self.camera, name).Value != value:
                raise ValueError(f"Camera changed saved ROI {name}.")
        self.image_width = values["Width"]
        self.image_height = values["Height"]
        self.offset_x = values["OffsetX"]
        self.offset_y = values["OffsetY"]
        self.rectified_width = config.rectified_width or self.image_width
        self.rectified_height = config.rectified_height or self.image_height

    def __init__(
        self,
        config: TriggeredCameraConfig,
    ) -> None:
        """Initializes the camera object.

        Args:
            config: The camera configuration (with laser settings).
        """
        super().__init__(config)
        homography = self._validated_homography(config)

        factory = pylon.TlFactory.GetInstance()
        devices = factory.EnumerateDevices()
        index = select_camera(
            [(d.GetModelName(), d.GetSerialNumber()) for d in devices],
            config.camera_id,
        )
        self.camera = pylon.InstantCamera(factory.CreateDevice(devices[index]))
        self.camera.Open()
        self._summary_logger.info(
            f"Using device {self.camera.GetDeviceInfo().GetModelName()}"
        )

        exposure_time = self.exposure_time(
            config.frame_rate, config.pixel_format
        )
        self.camera.ExposureTime.SetValue(exposure_time)
        if config.gain is not None:
            self._set_gain(config.gain)
        self._configure_acquisition(config.frame_rate, config.triggered_mode)

        self.camera.MaxNumBuffer.Value = config.buffer_size
        self.set_pixel_format(config.pixel_format)
        self._configure_geometry(config)

        def _rectify(img: np.ndarray) -> np.ndarray:
            """Apply the configured homography to one image.

            Args:
                img: The raw image to rectify.

            Returns:
                The rectified image, or the input when no homography is set.
            """
            if homography is None:
                return img
            return rectify_image(
                img, homography, (self.rectified_width, self.rectified_height)
            )

        self.rectify = _rectify

        self._led = config.illumination == "led"
        if self._led:
            self._configure_led(
                exposure_time, config.laser_interf, config.led_pulse_us
            )

        self._summary_logger.info(
            f"""Camera initialized with parameters:
            Real frame rate: {self.camera.ResultingFrameRate.Value} Hz,
            Exposure time: {exposure_time} µs,
            Image width: {config.image_width} px,
            Image height: {config.image_height} px,
            Offset X: {self.camera.OffsetX.Value},
            Offset Y: {self.camera.OffsetY.Value},
            Buffer size: {config.buffer_size}"""
        )
        # The LED stream starts in start(), as the laser's triggers do.
        if not self._led:
            self.camera.StartGrabbing()

        self.laser = self._build_laser(config)
        self._laser_freq = config.laser_freq
        self._laser_ener_percent = config.laser_ener_percent
        self._laser_interf = config.laser_interf

    @staticmethod
    def _build_laser(config: TriggeredCameraConfig) -> Laser | None:
        """Create the camera's laser, or None when not in triggered mode.

        The laser triggers/illuminates frames, so free-run acquisition needs
        none. The serial port renumbers across replugs, so resolve it when
        detect_laser_port is set.
        """
        if not config.triggered_mode:
            return None
        laser_port = config.laser_port
        if config.detect_laser_port:
            detected = Laser.detect_port()
            if not detected:
                raise RuntimeError(
                    "detect_laser_port is set but no laser was detected."
                )
            laser_port = detected[0]
        return Laser(laser_port, config.laser_name, config.laser_baud_rate)

    def _set_gain(self, gain_db: float) -> None:
        """Fix the camera's gain, with auto gain off.

        Args:
            gain_db: Gain in dB, within the camera's own range.

        Raises:
            ValueError: If the camera cannot take this gain.
        """
        auto = self.camera.GetNodeMap().GetNode("GainAuto")
        if auto is not None and genicam.IsWritable(auto):
            auto.SetValue("Off")
        node = self.camera.Gain
        if not node.Min <= gain_db <= node.Max:
            raise ValueError(
                f"gain {gain_db} dB is outside the camera's range "
                f"{node.Min} to {node.Max} dB."
            )
        node.SetValue(float(gain_db))
        self._summary_logger.info(f"Gain set to {gain_db} dB.")

    def _configure_led(
        self, exposure_us: int, interf_us: int, pulse_us: int
    ) -> None:
        """Fire the LED from the camera's own timers, every other frame.

        The PIV toolchain's flash sync (``02_acquisition._setup_flash_sync``),
        verified on the daA1440-220um: Counter1 divides exposure starts by
        two, so it turns active on frame A; Timer1 (Line1, flash A) and
        Timer2 (Line2, flash B) both start on that edge, so the pulse
        separation is the difference of their delays and immune to jitter.

        Args:
            exposure_us: Exposure time of every frame.
            interf_us: Start-to-start separation of the two pulses.
            pulse_us: Length of each pulse.
        """
        period_us = 1e6 / self.camera.ResultingFrameRate.Value
        timer1, timer2 = led_timer_delays_us(
            exposure_us, period_us, interf_us, pulse_us
        )
        cam = self.camera
        cam.CounterSelector.SetValue("Counter1")
        cam.CounterEventSource.SetValue("ExposureStart")
        cam.CounterTriggerSource.SetValue("Off")
        cam.CounterDuration.SetValue(2)
        cam.CounterResetSource.SetValue("Counter1End")
        for timer, delay in (("Timer1", timer1), ("Timer2", timer2)):
            cam.TimerSelector.SetValue(timer)
            cam.TimerTriggerSource.SetValue("Counter1Active")
            cam.TimerDuration.SetValue(pulse_us)
            cam.TimerDelay.SetValue(delay)
        for line, timer in (("Line1", "Timer1"), ("Line2", "Timer2")):
            cam.LineSelector.SetValue(line)
            cam.LineMode.SetValue("Output")
            cam.LineSource.SetValue(f"{timer}Active")
        self._summary_logger.info(
            f"LED pulses: {pulse_us} us, {interf_us} us apart (Timer1 delay "
            f"{timer1:.0f} us, Timer2 delay {timer2:.0f} us, frame period "
            f"{period_us:.0f} us)."
        )

    def start(self) -> None:
        """Start the illumination: the laser, or the LED's frame stream.

        The LED stream starts here, on a freshly reset Counter1, so the
        first frame grabbed is flash A and consecutive grabs pair as the
        laser's did.
        """
        if self._led:
            cam = self.camera
            # The camera keeps Counter1's count between sessions (the PIV
            # toolchain leaves it at 1, so the first frame would be B). This
            # camera has no Software reset source: reset through a pulse.
            cam.CounterSelector.SetValue("Counter1")
            cam.CounterResetSource.SetValue("SoftwareSignal1")
            cam.SoftwareSignalSelector.SetValue("SoftwareSignal1")
            cam.SoftwareSignalPulse.Execute()
            cam.CounterResetSource.SetValue("Counter1End")
            cam.StartGrabbing()
            # The first frame after the reset is never flashed (measured on
            # the daA1440-220um): drop it, or every pair would be B then A.
            cam.RetrieveResult(
                5000, pylon.TimeoutHandling_ThrowException
            ).Release()
            return
        if self.laser is None:
            return
        self._summary_logger.info("Starting the laser...")
        self.laser.send_command(
            self._laser_freq,
            self._laser_ener_percent,
            self._laser_interf,
            LaserStatus.ENABLE,
        )

    @classmethod
    def exposure_time(cls, frame_rate: int, pixel_format: str) -> int:
        """Returns the exposure time of the camera in µs.

        Returns:
            int: The exposure time in µs.
        """
        blind_time = cls.pixel_formats_data[pixel_format]["blind_time"]
        return int(np.floor(1 / frame_rate * 1_000_000 - blind_time))

    def _width(self) -> int:
        return self.rectified_width

    def _height(self) -> int:
        return self.rectified_height

    def set_pixel_format(self, pixel_format: str) -> None:
        """Sets the pixel format of the camera.

        Args:
            pixel_format (str): The pixel format to set.
        """
        try:
            self.camera.PixelFormat.SetValue(pixel_format)
            self._summary_logger.info(
                f"Pixel format set to: {self.camera.PixelFormat.GetValue()}"
            )
        except genicam.GenericException as e:
            self._summary_logger.error(
                f"Failed to set pixel format to {pixel_format}: {e}"
            )
            values = self.camera.PixelFormat.GetAvailableValues()  # type: ignore
            self._summary_logger.error(f"Available pixel formats: {values}")

    def set_exposure_time(self, exposure_time: int) -> None:
        """Sets the exposure time of the camera.

        Args:
            exposure_time: The exposure time in µs.
        """
        self.camera.ExposureTime.SetValue(exposure_time)
        self._summary_logger.info(f"Exposure time set to {exposure_time} µs.")

    def grab_image(self, timeout: int = 10000) -> np.ndarray | None:
        """Grab and rectify an 8-bit image, or return None for a failed grab."""
        result = self.grab_raw_frame(timeout)
        if result is None:
            return None
        image, _, _ = result
        return self.rectify(image.astype(np.uint8, copy=False))

    def grab_raw_frame(
        self, timeout: int = 10000
    ) -> tuple[np.ndarray, int, int] | None:
        """Grab a raw sensor frame and its acquisition metadata.

        Args:
            timeout: Maximum time to wait in milliseconds.

        Returns:
            A copy of the frame in its native dtype, the device timestamp
            in camera ticks, and the block ID. A failed grab returns None.

        Raises:
            RuntimeError: If the camera is not grabbing.
        """
        if not self.camera.IsGrabbing():
            raise RuntimeError("Camera is not grabbing images.")

        result = self.camera.RetrieveResult(
            timeout, pylon.TimeoutHandling_ThrowException
        )
        try:
            if result.GrabSucceeded():
                return (
                    np.array(result.Array),
                    int(result.TimeStamp),
                    int(result.BlockID),
                )
            self._episodic_logger.error(
                f"Error: {result.ErrorCode} - {result.ErrorDescription}"
            )
            return None
        finally:
            result.Release()

    def close(self) -> None:
        """Closes the camera and its laser."""
        if self.laser is not None:
            self.laser.close()
        self.camera.Close()
        self._summary_logger.info("Camera closed.")

    def _set_loggers(self) -> None:
        """Set up the summary and episodic loggers for the camera and laser."""
        # _set_loggers runs during super().__init__, before the laser exists.
        laser = getattr(self, "laser", None)
        if laser is not None:
            laser.set_loggers()
