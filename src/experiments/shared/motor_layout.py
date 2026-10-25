r"""Cylinder + propeller motor layout of the MyActuator CAN bus (setup v1).

Propellers and cylinders are homogeneous MyActuator CAN motors; their
role is defined by configuration:

- **Propellers** hold at a constant signed RPM, set once from their reset
  baseline and never commanded by the agent during an episode.
- **Cylinders** are the only motors the agent commands; its action
  dimension equals ``n_cylinders``.

Motor ordering is **cylinders-then-propellers**: the MyActuator node
applies the agent's action positionally (action index ``i`` ->
``motor_ids[i]``), so a width-``n_cylinders`` action addresses exactly
the cylinders while the propeller channels keep their reset baseline.

The agent outputs normalised commands in :math:`[-1, 1]`, scaled by each
motor's ``max_actuation_speed``. For a propeller at signed speed
:math:`s` RPM, ``max_actuation_speed = |s|`` and the reset baseline is
:math:`\operatorname{sign}(s)`, so

.. math::

    \text{baseline} \cdot \text{max\_actuation\_speed} = s \text{ RPM}.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["MotorLayout", "build_motor_layout"]

_EPS_RPM: float = 1.0


@dataclass(frozen=True)
class MotorLayout:
    """Resolved motor layout for a drag_control run.

    Motors are ordered **cylinders-then-propellers** so the agent's
    width-``n_cylinders`` action (applied positionally by the motor node)
    addresses exactly the cylinders; the trailing propeller channels stay
    at their reset baseline.

    Attributes:
        motor_ids: CAN ids in the order cylinders-then-propellers.
        max_actuation_speed: Per-motor max RPM, same order as ``motor_ids``.
        reset_baseline: Per-motor normalised reset value in [-1, 1], same
            order as ``motor_ids`` (cylinders 0.0, then propeller biases).
        n_props: Number of propellers.
        n_cylinders: Number of cylinders (= the agent action dimension).
    """

    motor_ids: list[int]
    max_actuation_speed: list[float]
    reset_baseline: list[float]
    n_props: int
    n_cylinders: int

    @property
    def n_total(self) -> int:
        """Total motor count (= ``n_props + n_cylinders``).

        Returns:
            The sum of ``n_props`` and ``n_cylinders``.
        """
        return self.n_props + self.n_cylinders


def _prop_signal(speed_rpm: float) -> tuple[float, float]:
    """Return ``(max_rpm, normalised_bias)`` for a propeller speed.

    Args:
        speed_rpm: Signed propeller speed in RPM.

    Returns:
        Tuple of ``(max_rpm, normalised_bias)``: the magnitude used as the
        motor's max actuation speed and the signed reset baseline in
        ``[-1, 1]``.
    """
    if speed_rpm > 0:
        return speed_rpm, 1.0
    if speed_rpm < 0:
        return -speed_rpm, -1.0
    return _EPS_RPM, 0.0


def build_motor_layout(
    *,
    prop_ids: list[int],
    prop_speeds_rpm: list[float],
    cylinder_ids: list[int],
    cylinder_max_rpm: float,
) -> MotorLayout:
    """Resolve the propeller + cylinder layout.

    Args:
        prop_ids: CAN ids of the propellers.
        prop_speeds_rpm: Signed RPM speeds, one per propeller.
        cylinder_ids: CAN ids of the cylinders.
        cylinder_max_rpm: Max cylinder RPM; the agent's [-1, 1] action
            scales to it.

    Returns:
        The resolved :class:`MotorLayout` with motors ordered
        cylinders-then-propellers (so the agent's width-``n_cylinders``
        action addresses exactly the cylinders).

    Raises:
        ValueError: If ``prop_ids`` and ``prop_speeds_rpm`` differ in length.
    """
    if len(prop_ids) != len(prop_speeds_rpm):
        raise ValueError(
            f"prop_ids length ({len(prop_ids)}) != "
            f"prop_speeds_rpm length ({len(prop_speeds_rpm)})"
        )

    n_props: int = len(prop_ids)
    n_cylinders: int = len(cylinder_ids)

    prop_signals: list[tuple[float, float]] = [
        _prop_signal(speed_rpm=float(s)) for s in prop_speeds_rpm
    ]
    prop_max: list[float] = [m for m, _ in prop_signals]
    prop_bias: list[float] = [b for _, b in prop_signals]

    # Cylinders first: the agent's width-n_cylinders action is applied
    # positionally by the motor node (action index i -> motor_ids[i]), so
    # cylinders must occupy indices 0..n_cylinders-1. Propellers follow and
    # are only ever set from their reset baseline (never by the agent).
    return MotorLayout(
        motor_ids=list[int](cylinder_ids) + list[int](prop_ids),
        max_actuation_speed=[cylinder_max_rpm] * n_cylinders + prop_max,
        reset_baseline=[0.0] * n_cylinders + prop_bias,
        n_props=n_props,
        n_cylinders=n_cylinders,
    )
