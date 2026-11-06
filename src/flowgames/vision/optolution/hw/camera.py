"""Camera class for grabbing images from the PIV camera."""

from __future__ import annotations

from typing import ClassVar

import numpy as np
from pypylon import genicam, pylon

from flowgames.vision.camera import Camera, TriggeredCameraConfig
from flowgames.vision.optolution.hw.laser import Laser, LaserStatus
from flowgames.vision.utils import rectify_image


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
            ValueError: If the frame rate, image height, pixel format or
                homography is outside what this camera accepts.
        """
        if config.frame_rate not in self.available_frame_rates:
            raise ValueError(
                f"Invalid frame rate. Must be in {self.available_frame_rates}"
            )
        if config.image_height is not None and config.image_height % 4 != 0:
            raise ValueError("Invalid image height.")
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
        """Apply the region of interest, centring it when no offset is given.

        Args:
            config: The camera configuration carrying the size and offsets.
        """
        self.image_width = config.image_width or self.camera.Width.Max
        self.image_height = config.image_height or self.camera.Height.Max
        self.camera.Width.SetValue(self.image_width)
        self.camera.Height.SetValue(self.image_height)

        self.offset_x = config.offset_x or int(
            (self.camera.Width.Max - self.image_width) / 2
        )
        self.offset_y = config.offset_y or int(
            (self.camera.Height.Max - self.image_height) / 2
        )
        self.camera.OffsetX.SetValue(self.offset_x)
        self.camera.OffsetY.SetValue(self.offset_y)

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

        self.camera = pylon.InstantCamera(
            pylon.TlFactory.GetInstance().CreateFirstDevice()
        )
        self.camera.Open()
        self._summary_logger.info(
            f"Using device {self.camera.GetDeviceInfo().GetModelName()}"
        )

        exposure_time = self.exposure_time(
            config.frame_rate, config.pixel_format
        )
        self.camera.ExposureTime.SetValue(exposure_time)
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
                img, homography, (self.image_width, self.image_height)
            )

        self.rectify = _rectify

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
        return self.image_width

    def _height(self) -> int:
        return self.image_height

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

    def grab_image(self, timeout=10000) -> np.ndarray | None:
        """Grabs an image from the camera.

        Returns:
            np.ndarray | None: The image grabbed or None if failed.
        """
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
            self._episodic_logger.error(
                f"Error: {grab_result.ErrorCode} -"
                f" {grab_result.ErrorDescription}"
            )
            return None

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
