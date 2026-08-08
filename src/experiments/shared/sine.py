"""Shared sine configuration parameters and validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

SINE_KEYS: tuple[str, ...] = ("amp", "bias", "freq_hz")


@dataclass(frozen=True)
class SineSpec:
    """Resolved sine parameters for one actuator drive."""

    amp: float
    bias: float
    freq_hz: float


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
    spec = SineSpec(**fields)
    if abs(spec.amp) + abs(spec.bias) > 1.0:
        raise ValueError(
            f"{context}: abs(amp) + abs(bias) > 1.0 "
            f"(amp={spec.amp}, bias={spec.bias})"
        )
    return spec
