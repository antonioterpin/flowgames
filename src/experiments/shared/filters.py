"""Filter factory functions for FlowGames filter bank nodes.

This module provides reusable filter factories for the filter bank aux node.
Each factory function creates a fresh filter instance when called.

Filter Factory Pattern:
    A filter factory is a callable that returns a new filter instance each time
    it is called. The filter bank node uses this pattern to maintain independent
    filter state across episodes.

    Example usage in launcher_fns:
        from experiments.shared.filters import (
            identity_filter_factory,
        )
        from flowgames.aux_nodes.filter_bank import launch_filter_bank

        def launch_filter_bank_new(config, agents_config, network_config):
            # Wrapper that injects the filter factory
            launch_filter_bank(
                config,
                agents_config,
                network_config,
                filter_fn_factory=identity_filter_factory,  # Pass the factory
            )
"""

from __future__ import annotations

from typing import Any

import numpy as np


def identity_filter_factory(width: int | None = None) -> Any:
    """Create an identity filter that passes values through unchanged.

    A ``None`` input -- the filter bank's episode-start bootstrap, before
    any value has arrived -- maps to a zero of the relayed value's shape:
    ``width`` zeros for an action of that width (the agents check the
    previous action's shape, and only a width-1 action accepts a scalar),
    else the scalar ``0.0``.

    Args:
        width: Width of the relayed vector, or ``None`` for a scalar.

    Returns:
        A callable returning its input unchanged, or the bootstrap zero for
        ``None``.
    """
    bootstrap: Any = 0.0 if width is None else np.zeros(width, np.float32)
    return lambda x: x if x is not None else bootstrap
