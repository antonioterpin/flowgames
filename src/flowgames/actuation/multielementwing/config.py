"""Configuration for the multielementwing actuator."""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import goggles as gg

from flowgames.actuation.config import (
    ActuationMode,
    ActuatorConfig,
    ActuatorModelName,
)
from flowgames.actuation.multielementwing.protocol import (
    MAX_PERIOD_US,
    MAX_STEP_DEG,
    MAX_TARE_SAMPLES,
    MIN_PERIOD_US,
    N_COORDS,
)
from flowgames.validation import is_number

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
    if not is_number(value) or not 0 < value <= high:
        raise ValueError(
            f"{name} must be a finite number in (0, {high}], got {value!r}."
        )


def _coerce_pose(value: object, name: str) -> tuple[float, ...]:
    """Check a pose of ``N_COORDS`` coordinates in [0, 1]; return a tuple.

    Args:
        value: Configuration value to validate, a list or tuple.
        name: Field name included in the validation error.

    Returns:
        The pose as a tuple of floats.

    Raises:
        ValueError: If ``value`` is not a sequence of ``N_COORDS`` finite
            numbers in [0, 1].
    """
    if not isinstance(value, (list, tuple)) or len(value) != N_COORDS:
        raise ValueError(
            f"{name} must be a list of {N_COORDS} coordinates, got {value!r}."
        )
    for coord in value:
        if not is_number(coord) or not 0.0 <= coord <= 1.0:
            raise ValueError(
                f"{name} coordinates must be numbers in [0, 1], got "
                f"{coord!r}."
            )
    return tuple(float(coord) for coord in value)


def _parse_filter_configs(value: object) -> list[gg.filters.FilterConfig]:
    """Turn a list of filters into filter configs.

    Args:
        value: Configuration value to parse: a list of mappings, as read
            from YAML, or of filter configs.

    Returns:
        One filter config per entry, in order.

    Raises:
        ValueError: If ``value`` is not a list, or an entry is neither a
            filter config nor a mapping with a ``type`` and, optionally, a
            ``parameters`` mapping.
    """
    if not isinstance(value, list):
        raise ValueError(f"filter_configs must be a list, got {value!r}.")
    configs = []
    for i, entry in enumerate(value):
        if isinstance(entry, gg.filters.FilterConfig):
            configs.append(entry)
            continue
        if not isinstance(entry, Mapping) or "type" not in entry:
            raise ValueError(
                f"filter_configs[{i}] must be a mapping with a type, got "
                f"{entry!r}."
            )
        if not isinstance(entry.get("parameters", {}), Mapping):
            raise ValueError(
                f"filter_configs[{i}] needs a mapping as parameters, got "
                f"{entry['parameters']!r}."
            )
        configs.append(gg.filters.FilterConfig.from_config(entry))
    return configs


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
        coord_min: Lower end of each coordinate's band, 12 values in
            [0, 1]. A command of -1 sets the coordinate here.
        coord_max: Upper end of each coordinate's band, 12 values in
            [0, 1], each at least its ``coord_min``. A command of 1 sets
            the coordinate here; equal ends hold the coordinate.
        home_pose: Pose the setup moves to with ``MOVE_TO`` during
            construction, before ``TARE``: 12 coordinates inside the
            bands, ``x1 y1 t1 ... t4``. None leaves the setup where it
            stands.
        tare_on_start: Send ``TARE`` during construction, at the home pose
            if one is set. The flow must be off.
        tare_settle_s: Wait before ``TARE`` with ``tare_on_start``, so the
            setup and the water come to rest after the home move.
        tare_samples: Samples averaged per load-cell channel by ``TARE``.
        filter_configs: The filter chain the forces of each telemetry sample
            go through; none by default.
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
    coord_min: tuple[float, ...] = (0.0,) * N_COORDS
    coord_max: tuple[float, ...] = (1.0,) * N_COORDS
    home_pose: tuple[float, ...] | None = None
    tare_on_start: bool = False
    tare_settle_s: float = 0.0
    tare_samples: int = 500
    filter_configs: list[gg.filters.FilterConfig] = field(default_factory=list)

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
        # Frozen dataclass: YAML gives lists, the config keeps tuples.
        for name in ("coord_min", "coord_max"):
            object.__setattr__(
                self, name, _coerce_pose(getattr(self, name), name)
            )
        bands = list(zip(self.coord_min, self.coord_max))
        for i, (low, high) in enumerate(bands):
            if low > high:
                raise ValueError(
                    f"coord_min must not exceed coord_max, but coordinate {i} "
                    f"has [{low}, {high}]."
                )
        if self.home_pose is not None:
            home = _coerce_pose(self.home_pose, "home_pose")
            for i, (coord, (low, high)) in enumerate(zip(home, bands)):
                if not low <= coord <= high:
                    raise ValueError(
                        f"home_pose coordinate {i} = {coord} is outside its "
                        f"band [{low}, {high}]."
                    )
            object.__setattr__(self, "home_pose", home)
        if not isinstance(self.tare_on_start, bool):
            raise ValueError("tare_on_start must be a boolean.")
        if not is_number(self.tare_settle_s) or self.tare_settle_s < 0:
            raise ValueError(
                "tare_settle_s must be a finite number >= 0, got "
                f"{self.tare_settle_s!r}."
            )
        _require_int_in(self.tare_samples, "tare_samples", 1, MAX_TARE_SAMPLES)
        object.__setattr__(
            self, "filter_configs", _parse_filter_configs(self.filter_configs)
        )
        self._check_filter_configs()

    def _check_filter_configs(self) -> None:
        """Build the filter chain once, so a bad filter fails at load.

        Raises:
            ValueError: If a filter is unknown or rejects its parameters.
        """
        for config in self.filter_configs:
            # bool is an int: goggles takes a window of True as 1.
            if isinstance(config.parameters.get("window_size"), bool):
                raise ValueError(
                    "filter_configs: window_size must be an integer, got "
                    f"{config.parameters['window_size']!r}."
                )
        try:
            gg.filters.create_concat_filter(self.filter_configs)
        except ValueError as exc:
            raise ValueError(f"filter_configs: {exc}") from exc

    @property
    def tare_timeout_s(self) -> float:
        """Longest wait for the ACK of ``TARE``, scaled with the samples.

        Returns:
            The expected ADC time of ``tare_samples`` plus a fixed margin.
        """
        adc_s = self.tare_samples * _TARE_READS_PER_SAMPLE / _ADC_SPS
        return adc_s + _TARE_MARGIN_S
