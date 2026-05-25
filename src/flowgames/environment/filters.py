"""Filter registry for the environment.

The environment and the agents resolve filter names against this registry when
compiling their filter configs. It is the goggles built-in filter set, exposed
under a flowgames-stable import path so callers don't depend on goggles
internals directly.
"""

import goggles as gg

FLOWGAMES_FILTERS: dict[str, type[gg.filters.Filter]] = dict(
    gg.filters.AVAILABLE_FILTERS
)
