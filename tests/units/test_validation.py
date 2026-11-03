"""Finite scalar validation without coercion."""

import numpy as np
import pytest

from flowgames.validation import is_number


@pytest.mark.parametrize("value", [0, -3, 1.25, np.float64(2.5), 10**400])
def test_numbers_are_accepted(value: object) -> None:
    """Signed, zero, fractional and arbitrarily large integers are numeric."""
    assert is_number(value), f"Expected a finite number: {value!r}"


@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.bool_(True),
        None,
        "1.2",
        1j,
        np.nan,
        np.inf,
        -np.inf,
        [],
        np.array([1]),
        np.array(1),
    ],
)
def test_other_values_are_rejected(value: object) -> None:
    """Configuration values must be finite numeric scalars, not containers."""
    assert not is_number(value), f"Expected rejection: {value!r}"
