"""Shared sine parameters + parsing for open_loop_optimization teams.

Both setups search the same actuator sine parameters (``amp``, ``bias``,
``freq_hz``). setup_v0 resolves one sine per team; setup_v1 resolves one per
CAN-addressed motor. :class:`SineSpec` and :func:`parse_sine` are the single
source of truth for those fields and for the ``|amp| + |bias| <= 1``
actuator-normalization rule *across these two open-loop setups*, so they
cannot drift apart. The same normalization rule is enforced independently at
runtime by ``launch_sine_agent`` (see ``experiments.shared.agents.sine``, an
algebraically equivalent per-actuator check); that runtime path is not yet
single-sourced through this module.
"""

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
    """Parse and validate the ``amp``/``bias``/``freq_hz`` sine fields.

    Args:
        values: Mapping holding the ``amp``, ``bias``, and ``freq_hz`` keys
            (already resolved, e.g. after applying any broadcast defaults).
        context: Label used in error messages (e.g. ``"team 'motor'"``).

    Returns:
        The resolved :class:`SineSpec`.

    Raises:
        ValueError: If a sine field is missing, non-numeric, or violates
            ``|amp| + |bias| <= 1`` (the actuator-normalization constraint).
    """
    missing = [k for k in SINE_KEYS if values.get(k) is None]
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
