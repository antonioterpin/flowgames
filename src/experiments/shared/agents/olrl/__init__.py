"""OLRL agent utilities for FlowGames experiments."""

from typing import Any


def launch_olrl_agent(*args: Any, **kwargs: Any) -> None:
    """Import and invoke the optional OLRL launcher lazily.

    Args:
        *args: Positional arguments forwarded to the launcher.
        **kwargs: Keyword arguments forwarded to the launcher.
    """
    # Import the optional optimizer only when the agent is launched.
    from .launch import launch_olrl_agent as launch  # noqa: PLC0415

    launch(*args, **kwargs)


__all__ = ["launch_olrl_agent"]
