"""Shared sine configuration parameters and validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

SINE_KEYS: tuple[str, ...] = ("amp", "bias", "freq_hz")


@dataclass(frozen=True)
class SineSpec:
    """Resolved sine parameters for one actuator drive."""

    amp: float
    bias: float
    freq_hz: float

    def value(self, elapsed_s: float) -> float:
        """Evaluate the offset sinusoid at the elapsed episode time."""
        return self.bias + self.amp * math.sin(
            2.0 * math.pi * self.freq_hz * elapsed_s
        )


def parse_sine(values: dict[str, Any], *, context: str) -> SineSpec:
    """Parse and validate the ``amp``/``bias``/``freq_hz`` sine fields."""
    missing = [key for key in SINE_KEYS if values.get(key) is None]
    if missing:
        raise ValueError(f"{context}: missing sine parameters {missing}")
    fields: dict[str, float] = {}
    for key in SINE_KEYS:
        try:
            fields[key] = float(values[key])
        except (TypeError, ValueError) as err:
            raise ValueError(
                f"{context}: non-numeric sine field '{key}': {values[key]!r}"
            ) from err
    if not all(math.isfinite(value) for value in fields.values()):
        raise ValueError(f"{context}: sine parameters must be finite")
    spec = SineSpec(**fields)
    if abs(spec.amp) + abs(spec.bias) > 1.0:
        raise ValueError(
            f"{context}: abs(amp) + abs(bias) > 1.0 "
            f"(amp={spec.amp}, bias={spec.bias})"
        )
    return spec


def parse_sines(
    values: dict[str, Any], dimensions: int, *, context: str
) -> tuple[SineSpec, ...]:
    """Broadcast scalar sine parameters or validate one value per actuator."""
    if dimensions < 1:
        raise ValueError(f"{context}: dimensions must be positive")
    fields: dict[str, list[Any]] = {}
    for key in SINE_KEYS:
        value = values.get(key)
        if isinstance(value, (list, tuple)):
            if len(value) != dimensions:
                raise ValueError(
                    f"{context}: '{key}' list length ({len(value)}) "
                    f"does not match action dimensions ({dimensions})"
                )
            fields[key] = list(value)
        else:
            fields[key] = [value] * dimensions
    return tuple(
        parse_sine(
            {key: fields[key][index] for key in SINE_KEYS},
            context=f"{context}[{index}]",
        )
        for index in range(dimensions)
    )
