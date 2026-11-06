"""Map firmware coordinates to normalized controls within configured bands."""

from collections.abc import Sequence

from flowgames.actuation.actuator import ActuationCommand
from flowgames.validation import is_number


def coords_to_command(
    pose: Sequence[float],
    coord_min: Sequence[float] | None = None,
    coord_max: Sequence[float] | None = None,
) -> ActuationCommand:
    """Turn a pose in firmware coordinates into an actuation command.

    The inverse of the driver's mapping onto the bands, so a pose can be
    sent with ``apply``. A coordinate with a zero-width band gets 0, since
    every command holds it at its band.

    Args:
        pose: 12 coordinates inside the bands, ``x1 y1 t1 ... t4``.
        coord_min: Lower band ends, as in the driver config; 0 if None.
        coord_max: Upper band ends, as in the driver config; 1 if None.

    Returns:
        Coordinate index -> normalized value in [-1, 1].

    Raises:
        ValueError: If the pose or bands have the wrong length, contain
            invalid coordinates, or the pose lies outside the bands.
    """
    lows = [0.0] * len(pose) if coord_min is None else coord_min
    highs = [1.0] * len(pose) if coord_max is None else coord_max
    if not len(pose) == len(lows) == len(highs):
        raise ValueError("pose and bands must have the same length")
    for coord, low, high in zip(pose, lows, highs, strict=True):
        if not all(is_number(v) for v in (coord, low, high)) or not (
            0.0 <= low <= coord <= high <= 1.0
        ):
            raise ValueError("pose coordinates must lie inside bands in [0, 1]")
    return {
        i: 2.0 * (c - low) / (high - low) - 1.0 if high > low else 0.0
        for i, (c, low, high) in enumerate(zip(pose, lows, highs, strict=True))
    }
