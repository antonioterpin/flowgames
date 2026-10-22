"""Configuration for the multielementwing actuator."""

import math
from dataclasses import dataclass

from flowgames.actuation.actuator import (
    ActuationMode,
    ActuatorConfig,
    ActuatorModelName,
)
from flowgames.actuation.hw.multielementwing.protocol import (
    MAX_PERIOD_US,
    MAX_STEP_DEG,
    MAX_TARE_SAMPLES,
    MIN_PERIOD_US,
)

# TARE reads every load-cell channel pair 4 times per sample at the ADS1256
# data rate, so 500 samples take about 4 s.
_TARE_READS_PER_SAMPLE = 4
_ADC_SPS = 500
# Added to the expected TARE time for USB and firmware overhead.
_TARE_MARGIN_S = 2.0


def _require_int_in(value: object, name: str, low: int, high: int) -> None:
    """Reject booleans, non-integers and integers outside ``[low, high]``.

    Args:
        value: Configuration value to validate.
        name: Field name included in the validation error.
        low: Smallest accepted value.
        high: Largest accepted value.

    Raises:
        ValueError: If ``value`` is not an integer in ``[low, high]``.
    """
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or not low <= value <= high
    ):
        raise ValueError(
            f"{name} must be an integer in [{low}, {high}], got {value!r}."
        )


def _require_positive_number(
    value: object, name: str, high: float = math.inf
) -> None:
    """Reject booleans, non-numbers and values outside ``(0, high]``.

    Args:
        value: Configuration value to validate.
        name: Field name included in the validation error.
        high: Largest accepted value; NaN and infinity are always rejected.

    Raises:
        ValueError: If ``value`` is not a finite number in ``(0, high]``.
    """
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not 0 < value <= high
    ):
        raise ValueError(
            f"{name} must be a finite number in (0, {high}], got {value!r}."
        )


@dataclass(frozen=True)
class ActuatorConfigMultiElementWing(ActuatorConfig):
    """Configuration for the multielementwing setup (12 servos, 8 load cells).

    Attributes:
        actuator_model: The registry name of the setup.
        actuation_mode: Always ``"position"``: commands are absolute poses.
        port: Data port of the Teensy (its second USB CDC port). The
            default is its usual Linux name.
        period_us: Control-tick period sent with ``START_STREAM``.
        max_step_deg: Largest servo-angle step per tick while streaming.
        watchdog_ms: Host silence after which the firmware freezes the
            target. The driver pings after a quarter of it.
        move_to_step_deg: Largest servo-angle step per interpolation step
            of a blocking ``MOVE_TO`` (``apply(..., wait=True)``).
        move_to_step_delay_ms: Pause after each ``MOVE_TO`` step.
        reply_timeout_s: Wait for the ACK of a non-blocking command before
            it is resent once.
        wait_timeout_s: Upper bound for ``apply(wait=True)``, i.e. for the
            ACK of ``MOVE_TO``, which arrives after the motion.
        feedback_stale_after_s: Telemetry older than this makes
            ``get_feedback`` fail (outside ``MOVE_TO``); longer than one
            tick.
        tare_on_start: Send ``TARE`` during construction. The flow must be
            off.
        tare_samples: Samples averaged per load-cell channel by ``TARE``.
    """

    actuator_model: ActuatorModelName = "MultiElementWing"
    actuation_mode: ActuationMode = "position"
    port: str = "/dev/ttyACM1"
    period_us: int = 20_000
    max_step_deg: float = 3.0
    watchdog_ms: int = 500
    move_to_step_deg: float = 1.0
    move_to_step_delay_ms: int = 20
    reply_timeout_s: float = 0.04
    wait_timeout_s: float = 30.0
    feedback_stale_after_s: float = 0.1
    tare_on_start: bool = False
    tare_samples: int = 500

    def __post_init__(self) -> None:
        """Validates the configuration parameters."""
        super().__post_init__()
        if self.actuation_mode != "position":
            raise ValueError(
                "The multielementwing supports only 'position' mode, got "
                f"{self.actuation_mode!r}."
            )
        if not isinstance(self.port, str) or not self.port:
            raise ValueError("port must be a non-empty string.")
        _require_int_in(
            self.period_us, "period_us", MIN_PERIOD_US, MAX_PERIOD_US
        )
        _require_positive_number(
            self.max_step_deg, "max_step_deg", MAX_STEP_DEG
        )
        _require_int_in(self.watchdog_ms, "watchdog_ms", 1, 0xFFFFFFFF)
        _require_positive_number(
            self.move_to_step_deg, "move_to_step_deg", MAX_STEP_DEG
        )
        _require_int_in(
            self.move_to_step_delay_ms, "move_to_step_delay_ms", 0, 0xFFFF
        )
        _require_positive_number(self.reply_timeout_s, "reply_timeout_s")
        _require_positive_number(self.wait_timeout_s, "wait_timeout_s")
        _require_positive_number(
            self.feedback_stale_after_s, "feedback_stale_after_s"
        )
        if self.feedback_stale_after_s <= self.period_us / 1e6:
            raise ValueError(
                "feedback_stale_after_s must be longer than one tick "
                f"({self.period_us / 1e6} s), got "
                f"{self.feedback_stale_after_s}."
            )
        if not isinstance(self.tare_on_start, bool):
            raise ValueError("tare_on_start must be a boolean.")
        _require_int_in(self.tare_samples, "tare_samples", 1, MAX_TARE_SAMPLES)

    @property
    def tare_timeout_s(self) -> float:
        """Longest wait for the ACK of ``TARE``, scaled with the samples.

        Returns:
            The expected ADC time of ``tare_samples`` plus a fixed margin.
        """
        adc_s = self.tare_samples * _TARE_READS_PER_SAMPLE / _ADC_SPS
        return adc_s + _TARE_MARGIN_S
