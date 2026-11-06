"""Select measured wings independently of the controlled elements."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from experiments.multielementwing_control.setup_v1.filters import (
    check_active_elements,
)
from flowgames.actuation.multielementwing.feedback import FEEDBACK_NAMES
from flowgames.validation import is_number


@dataclass(frozen=True)
class WingForces:
    """Sum a nonempty set of physical wing IDs in mN."""

    active_elements: int
    elements: tuple[int, ...]
    lift_sign: float = 1.0
    drag_sign: float = 1.0

    @classmethod
    def make(
        cls,
        active_elements: int,
        elements: Sequence[int] | None = None,
        *,
        lift_sign: float = 1.0,
        drag_sign: float = 1.0,
    ) -> "WingForces":
        """Select active wings; reject duplicates and parked wings."""
        count = check_active_elements(active_elements)
        if elements is not None and (
            not isinstance(elements, Sequence)
            or isinstance(elements, (str, bytes))
        ):
            raise ValueError(
                "reward.elements must be a list of active wing IDs"
            )
        selected = tuple(range(1, count + 1) if elements is None else elements)
        if not selected or any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or not 1 <= value <= count
            for value in selected
        ):
            raise ValueError("reward.elements must select active wing IDs")
        if len(set(selected)) != len(selected):
            raise ValueError("reward.elements must not contain duplicate wings")
        for name, value in (("lift_sign", lift_sign), ("drag_sign", drag_sign)):
            if not is_number(value) or value not in (-1, 1):
                raise ValueError(f"{name} must be 1 or -1")
        return cls(count, selected, lift_sign, drag_sign)

    def read(self, feedback: object) -> tuple[float, float] | None:
        """Sum selected finite channels unless the ADC reports a failure.

        The simulated actuator echoes at most 12 coordinates without forces.
        Unselected channels cannot contaminate the selected force sum.
        """
        sample = np.asarray(feedback, dtype=float).ravel()
        if sample.size in (3 * self.active_elements, 12):
            return (0.0, 0.0) if np.isfinite(sample).all() else None
        if sample.size != len(FEEDBACK_NAMES):
            return None
        if sample[FEEDBACK_NAMES.index("adc_error")] != 0:
            return None
        pairs = np.array(
            [
                [
                    sample[FEEDBACK_NAMES.index(f"L{wing}")],
                    sample[FEEDBACK_NAMES.index(f"D{wing}")],
                ]
                for wing in self.elements
            ]
        )
        if not np.isfinite(pairs).all():
            return None
        lift, drag = pairs.sum(axis=0)
        if not np.isfinite([lift, drag]).all():
            return None
        return self.lift_sign * float(lift), self.drag_sign * float(drag)

    def observation(self, feedback: object) -> np.ndarray:
        """Expose selected forces; invalid samples stay NaN."""
        forces = self.read(feedback)
        return np.asarray(forces if forces is not None else [np.nan, np.nan])

    def search_observation(self, feedback: object) -> np.ndarray:
        """Add command acceptance so searches cannot score refused poses."""
        sample = np.asarray(feedback, dtype=float).ravel()
        accepted = True
        if sample.size == len(FEEDBACK_NAMES):
            accepted = all(
                sample[FEEDBACK_NAMES.index(flag)] == 0
                for flag in ("target_refused", "path_blocked")
            )
        return np.append(self.observation(sample), float(accepted))
