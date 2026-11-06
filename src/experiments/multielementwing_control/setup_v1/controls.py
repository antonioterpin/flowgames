"""Normalized wing controls and their recorded channel identities."""

from collections.abc import Mapping, Sequence

import numpy as np


def action_array(action: Sequence[float], names: Sequence[str]) -> np.ndarray:
    """Validate one normalized control per active coordinate."""
    values = np.asarray(action, dtype=float)
    if (
        values.shape != (len(names),)
        or not np.isfinite(values).all()
        or np.any(abs(values) > 1)
    ):
        raise ValueError(
            f"action must contain {len(names)} finite values in [-1, 1]"
        )
    return values


def trial_action(
    params: Mapping[str, float], names: Sequence[str]
) -> np.ndarray:
    """Keep action-channel identities in trial records and replays."""
    if set(params) != set(names):
        raise ValueError(
            "Trial controls must match the active coordinate names"
        )
    return action_array([params[name] for name in names], names)
