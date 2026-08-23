"""PPO agent utilities for FlowGames experiments."""

from typing import Any


def launch_ppo_agent(*args: Any, **kwargs: Any) -> None:
    """Import and invoke the optional SB3 launcher lazily.

    Args:
        *args: Positional arguments forwarded to the PPO launcher.
        **kwargs: Keyword arguments forwarded to the PPO launcher.

    The deferred import avoids a package-initialization cycle through
    ``flowgames.agents.types`` and ``flowgames.environment`` when tests import
    the PPO episode strategy directly.
    """
    # Keep the optional SB3 dependency lazy until this agent is selected.
    from .launch import launch_ppo_agent as launch  # noqa: PLC0415

    launch(*args, **kwargs)


__all__ = ["launch_ppo_agent"]
