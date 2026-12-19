"""FlowGames' own filters, in goggles' filter interface.

They chain with goggles' filters (``gg.filters.create_concat_filter``,
given a registry that names them) and run on NumPy or JAX arrays alike.
"""

from __future__ import annotations

from collections.abc import Mapping

import goggles as gg

Array = gg.filters.Array
State = gg.filters.State


def parse_filter_configs(
    value: object,
    *,
    available_filters: dict[str, type[gg.filters.Filter]] | None = None,
) -> list[gg.filters.FilterConfig]:
    """Normalize and validate an ordered filter chain before use.

    Args:
        value: A list of mappings or already parsed filter configurations.
        available_filters: Optional registry used to validate filter names
            and constructor parameters; defaults to the built-in filters.

    Returns:
        A new list of filter configurations in the supplied order.

    Raises:
        ValueError: If the list, an entry, or its filter parameters are invalid.
    """
    if not isinstance(value, list):
        raise ValueError(f"filter_configs must be a list, got {value!r}.")
    configs = []
    for i, entry in enumerate(value):
        if isinstance(entry, gg.filters.FilterConfig):
            parameters = entry.parameters
        elif isinstance(entry, Mapping) and "type" in entry:
            parameters = entry.get("parameters", {})
        else:
            raise ValueError(
                f"filter_configs[{i}] must be a mapping with a type, got "
                f"{entry!r}."
            )
        if not isinstance(parameters, Mapping):
            raise ValueError(
                f"filter_configs[{i}] needs a mapping as parameters, got "
                f"{parameters!r}."
            )
        # bool is an int: the filter constructors accept True as a window of 1.
        if isinstance(parameters.get("window_size"), bool):
            raise ValueError(
                f"filter_configs[{i}]: window_size must be an integer, got "
                f"{parameters['window_size']!r}."
            )
        configs.append(
            entry
            if isinstance(entry, gg.filters.FilterConfig)
            else gg.filters.FilterConfig.from_config(entry)
        )
    registry = (
        gg.filters.AVAILABLE_FILTERS
        if available_filters is None
        else available_filters
    )
    try:
        gg.filters.create_concat_filter(configs, available_filters=registry)
    except ValueError as exc:
        raise ValueError(f"filter_configs: {exc}") from exc
    return configs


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
