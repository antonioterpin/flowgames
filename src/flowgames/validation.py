"""Scalar predicates shared by configuration validators."""

from typing import TypeGuard

import numpy as np


def is_number(value: object) -> TypeGuard[int | float]:
    """Accept finite ints and floats; reject booleans and strings."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (isinstance(value, int) or bool(np.isfinite(value)))
    )
