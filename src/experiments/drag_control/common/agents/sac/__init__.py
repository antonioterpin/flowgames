"""SAC agent utilities for drag-control experiments."""

from typing import Any


def launch_sac_agent(*args: Any, **kwargs: Any) -> None:
    """Import the optional SB3 launcher only when it is invoked."""
    # Keep the optional SB3 dependency lazy until this agent is selected.
    from .launch import launch_sac_agent as launch  # noqa: PLC0415

    launch(*args, **kwargs)


__all__ = ["launch_sac_agent"]
