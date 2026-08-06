"""The actuator command/feedback unit convention, in one place.

Commands are normalized to ``[-1, 1]`` against the actuator's native cap
(``max_actuation_speed``); feedback is reported in the actuator's native
hardware unit (RPM for the speed motors) by **every** backend, hardware
and simulation alike. A consumer overlaying the two therefore never
branches on the backend or on the actuator model: the only fact it needs
is the native cap, and :func:`overlay_scales` is the one implementation
of that overlay -- the browser viewers and the hardware dashboard all
take their series scales from it.

An actuator whose feedback is not comparable to its command in any unit
(the Apisqueen ESC reports RPM for a throttle command) declares that in
its node config (``publish_feedback: false`` / ``feedback: false``)
instead of being special-cased by consumers.
"""

from __future__ import annotations

__all__ = ["overlay_scales"]


def overlay_scales(
    max_native: float, *, normalized_axis: bool = False
) -> tuple[float, float]:
    """Scales putting a normalized command and its feedback on one axis.

    Args:
        max_native: The actuator's native cap (``max_actuation_speed``)
            the normalized command is scaled against.
        normalized_axis: Plot on the normalized ``[-1, 1]`` axis instead
            of the native-unit axis.

    Returns:
        The ``(command, feedback)`` series scales: ``(max_native, 1.0)``
        on the native axis, ``(1.0, 1.0 / max_native)`` on the
        normalized axis.

    Raises:
        ValueError: If ``max_native`` is not a positive number.
    """
    cap = float(max_native)
    if not cap > 0.0:
        raise ValueError(
            f"max_native must be a positive number, got {max_native!r}."
        )
    if normalized_axis:
        return 1.0, 1.0 / cap
    return cap, 1.0
