"""Load cell interface and configuration."""

import abc
from collections.abc import Callable

import numpy as np

from flowgames.loadcell.can.config import LoadCellConfig

__all__ = ["LoadCell", "LoadCellConfig", "ReadingCallback"]

# Called with each new ``[lift, drag]`` reading, in mN.
ReadingCallback = Callable[[np.ndarray], None]


class LoadCell(abc.ABC):
    """A lift/drag load cell, as the load cell node drives it."""

    @abc.abstractmethod
    def read(self) -> np.ndarray:
        """Returns the latest lift and drag, in mN.

        Returns:
            ``[lift, drag]``, NaN where no good reading is available.
        """

    @abc.abstractmethod
    def tare(self) -> None:
        """Zeroes both channels on their present load, and lets it settle."""

    @abc.abstractmethod
    def close(self) -> None:
        """Releases the load cell; safe to call twice."""
