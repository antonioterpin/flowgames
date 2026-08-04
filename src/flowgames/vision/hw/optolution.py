"""Camera class for grabbing images from the PIV camera."""

from __future__ import annotations

from typing import ClassVar

import goggles as gg
import numpy as np
from pypylon import genicam, pylon

from flowgames.vision.camera import Camera, TriggeredCameraConfig
from flowgames.vision.hw.laser import Laser, LaserStatus
from flowgames.vision.utils import rectify_image

summary_logger: gg.GogglesLogger | None = None
episodic_logger: gg.GogglesLogger | None = None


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

    def __init__(  # noqa: PLR0912, PLR0915
        self,
        config: TriggeredCameraConfig,
    ) -> None:
        """Initializes the camera object.

        Args:
            config: The camera configuration (with laser settings).
        """
        super().__init__(config)
        assert (
            summary_logger is not None
        ), "summary_logger is None in OptolutionCamera __init__"
        buffer_size = config.buffer_size
        frame_rate = config.frame_rate
        image_width = config.image_width
        image_height = config.image_height
        offset_x = config.offset_x
        offset_y = config.offset_y
        homography = config.homography
        pixel_format = config.pixel_format
        triggered_mode = config.triggered_mode
        if frame_rate not in self.available_frame_rates:
            raise ValueError(
                f"Invalid frame rate. Must be in {self.available_frame_rates}"
            )
        if image_height is not None and image_height % 4 != 0:
            raise ValueError("Invalid image height.")
        if homography is not None:
            try:
                homography = np.array(homography)
            except Exception as err:
                raise ValueError("Invalid homography matrix.") from err
        if (
            not isinstance(pixel_format, str)
            or pixel_format not in self.pixel_formats_data.keys()
        ):
            raise ValueError(
                "Invalid pixel format. Choices:"
                f" {self.pixel_formats_data.keys()}"
            )

        # Create an instant camera object with the camera device found first.
        self.camera = pylon.InstantCamera(
            pylon.TlFactory.GetInstance().CreateFirstDevice()
        )
        self.camera.Open()
        summary_logger.info(
            f"Using device {self.camera.GetDeviceInfo().GetModelName()}"
        )

        exposure_time = self.exposure_time(frame_rate, pixel_format)
        self.camera.ExposureTime.SetValue(exposure_time)
        if triggered_mode:
            summary_logger.info("Camera configured in trigger mode.")
            self.camera.AcquisitionFrameRateEnable.Value = False
            self.camera.TriggerSource.Value = "Line2"
            self.camera.TriggerSelector.Value = "FrameStart"
            self.camera.TriggerMode.Value = "On"
            self.camera.ExposureMode.Value = "Timed"
        else:
            summary_logger.info("Camera configured in free run mode.")
            self.camera.AcquisitionFrameRateEnable.Value = True
            self.camera.AcquisitionFrameRate.Value = frame_rate

        self.camera.MaxNumBuffer.Value = buffer_size

        # Set the pixel format
        self.set_pixel_format(pixel_format)

        # Set the image width and height
        if not image_width:
            self.image_width = self.camera.Width.Max
        else:
            self.image_width = image_width
        if not image_height:
            self.image_height = self.camera.Height.Max
        else:
            self.image_height = image_height

        self.camera.Width.SetValue(self.image_width)
        self.camera.Height.SetValue(self.image_height)

        # Set the offset
        self.offset_x = offset_x
        self.offset_y = offset_y
        if not offset_x:
            self.offset_x = int((self.camera.Width.Max - self.image_width) / 2)
        if not offset_y:
            self.offset_y = int(
                (self.camera.Height.Max - self.image_height) / 2
            )

        self.camera.OffsetX.SetValue(self.offset_x)
        self.camera.OffsetY.SetValue(self.offset_y)

        self.rectify = lambda img: img
        if homography is not None:
            self.rectify = lambda img: rectify_image(
                img, homography, (self.image_width, self.image_height)
            )

        summary_logger.info(
            f"""Camera initialized with parameters:
            Real frame rate: {self.camera.ResultingFrameRate.Value} Hz,
            Exposure time: {exposure_time} µs,
            Image width: {image_width} px,
            Image height: {image_height} px,
            Offset X: {self.camera.OffsetX.Value},
            Offset Y: {self.camera.OffsetY.Value},
            Buffer size: {buffer_size}"""
        )

        # Start grabbing images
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

    def start(self) -> None:
        """Enable the laser illumination (no-op when there is no laser)."""
        if self.laser is None:
            return
        assert summary_logger is not None, "summary_logger is None in start"
        summary_logger.info("Starting the laser...")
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
        return self.image_width

    def _height(self) -> int:
        return self.image_height

    def set_pixel_format(self, pixel_format: str) -> None:
        """Sets the pixel format of the camera.

        Args:
            pixel_format (str): The pixel format to set.
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in set_pixel_format"
        try:
            self.camera.PixelFormat.SetValue(pixel_format)
            summary_logger.info(
                f"Pixel format set to: {self.camera.PixelFormat.GetValue()}"
            )
        except genicam.GenericException as e:
            summary_logger.error(
                f"Failed to set pixel format to {pixel_format}: {e}"
            )
            values = self.camera.PixelFormat.GetAvailableValues()  # type: ignore
            summary_logger.error(f"Available pixel formats: {values}")

    def set_exposure_time(self, exposure_time: int) -> None:
        """Sets the exposure time of the camera.

        Args:
            exposure_time: The exposure time in µs.
        """
        assert (
            summary_logger is not None
        ), "summary_logger is None in set_exposure_time"
        self.camera.ExposureTime.SetValue(exposure_time)
        summary_logger.info(f"Exposure time set to {exposure_time} µs.")

    def grab_image(self, timeout=10000) -> np.ndarray | None:
        """Grabs an image from the camera.

        Returns:
            np.ndarray | None: The image grabbed or None if failed.
        """
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in OptolutionCamera grab_image"
        if not self.camera.IsGrabbing():
            raise RuntimeError("Camera is not grabbing images.")

        # Wait for an image and then retrieve it.
        grab_result = self.camera.RetrieveResult(
            timeout, pylon.TimeoutHandling_ThrowException
        )

        # Image grabbed successfully
        if grab_result.GrabSucceeded():
            # Access the image data.
            img = np.array(grab_result.Array, dtype=np.uint8)
            grab_result.Release()
            return self.rectify(img)
        else:
            episodic_logger.error(
                f"Error: {grab_result.ErrorCode} -"
                f" {grab_result.ErrorDescription}"
            )
            return None

    def close(self) -> None:
        """Closes the camera and its laser."""
        assert (
            summary_logger is not None
        ), "summary_logger is None in OptolutionCamera close"
        if self.laser is not None:
            self.laser.close()
        self.camera.Close()
        summary_logger.info("Camera closed.")

    def _set_loggers(self) -> None:
        """Set up the summary and episodic loggers for the camera and laser."""
        global summary_logger, episodic_logger
        summary_logger, episodic_logger = self.get_loggers()
        assert (
            summary_logger is not None
        ), "summary_logger is None in OptolutionCamera _set_loggers"
        assert (
            episodic_logger is not None
        ), "episodic_logger is None in OptolutionCamera _set_loggers"
        # _set_loggers runs during super().__init__, before the laser exists.
        laser = getattr(self, "laser", None)
        if laser is not None:
            laser.set_loggers()
