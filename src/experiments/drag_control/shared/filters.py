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


def identity_filter_factory() -> Any:
    """Create an identity filter that passes values through unchanged.

    Returns:
        A callable that accepts any value and returns it unchanged, except that
        a ``None`` input is mapped to ``0.0`` to provide a valid bootstrap
        value.
    """
    return lambda x: x if x is not None else 0.0
