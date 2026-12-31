"""Pontryagin agent utilities for FlowGames experiments."""

from typing import Any


def launch_pontryagin_agent(*args: Any, **kwargs: Any) -> None:
    """Import and invoke the optional Pontryagin launcher lazily.

    Args:
        *args: Positional arguments forwarded to the launcher.
        **kwargs: Keyword arguments forwarded to the launcher.
    """
    from .launch import launch_pontryagin_agent as launch  # noqa: PLC0415

    launch(*args, **kwargs)


__all__ = ["launch_pontryagin_agent"]
