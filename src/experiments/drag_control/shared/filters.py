"""Filter factory functions for FlowGames filter bank nodes.

This module provides reusable filter factories for the filter bank aux node.
Each factory function creates a fresh filter instance when called.

Filter Factory Pattern:
    A filter factory is a callable that returns a new filter instance each time
    it is called. The filter bank node uses this pattern to maintain independent
    filter state across episodes.

    Example usage in launcher_fns:
        from experiments.drag_control.shared.filters import (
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


def identity_filter_factory(initial_value: Any = 0.0) -> Any:
    """Create an identity filter that passes values through unchanged.

    Args:
        initial_value: Bootstrap value used before the first input. Sequences
            become float32 arrays so they can be transported as observations.

    Returns:
        A callable that passes values through, replacing ``None`` with the
        bootstrap value (zero by default).
    """
    bootstrap = (
        np.asarray(initial_value, dtype=np.float32)
        if isinstance(initial_value, (list, tuple))
        else initial_value
    )
    return lambda x: x if x is not None else bootstrap
