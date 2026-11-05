"""FlowGames' own filters, in goggles' filter interface.

They chain with goggles' filters (``gg.filters.create_concat_filter``,
given a registry that names them) and run on NumPy or JAX arrays alike.
"""

from __future__ import annotations

import goggles as gg

Array = gg.filters.Array
State = gg.filters.State


class StdFilter(gg.filters.Filter):
    """Rolling population standard deviation, element by element.

    Uses all available samples until the window fills. Variance is computed
    from moving first and second moments and clipped at zero for rounding.
    Use floating-point inputs; large offsets relative to the variation can
    lose precision even with float64. A short preceding moving average can
    attenuate high-frequency noise.
    """

    def __init__(self, window_size: int, prefix: str = "") -> None:
        """Initialize the filter.

        Args:
            window_size: How many of the last samples are spread.
            prefix: Optional filter name prefix.

        Raises:
            ValueError: If ``window_size`` is not a positive integer.
        """
        super().__init__(prefix=prefix)
        self._mean = gg.filters.AverageFilter(window_size)
        self._mean_square = gg.filters.AverageFilter(window_size)
        self.window_size = window_size

    def init_state(self, data: Array) -> State:
        """Allocate the two averages' windows, shaped as ``data``.

        Args:
            data: Sample input determining the windows' shape and dtype.

        Returns:
            The samples' window and their squares' window.
        """
        return (
            self._mean.init_state(data),
            self._mean_square.init_state(data),
        )

    def apply(self, state: State, data: Array) -> tuple[State, Array]:
        """Insert ``data`` and return the window's spread.

        Args:
            state: The two averages' windows.
            data: Input array.

        Returns:
            ``(new_state, spread)``, the spread shaped as ``data``.
        """
        mean_state, mean_square_state = state
        mean_state, mean = self._mean.apply(mean_state, data)
        mean_square_state, mean_square = self._mean_square.apply(
            mean_square_state, data * data
        )
        variance = (mean_square - mean * mean).clip(min=0)
        return (mean_state, mean_square_state), variance**0.5

    def _name(self) -> str:
        """Return a short descriptive name.

        Returns:
            Name string including the window size.
        """
        return f"StdFilter({self.window_size})"
