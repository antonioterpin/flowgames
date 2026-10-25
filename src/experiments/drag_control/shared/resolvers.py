"""OmegaConf resolvers drag_control's Hydra configs interpolate.

Imported by each setup's ``configs`` package, so the resolvers are
registered before Hydra composes a drag_control config.
"""

from __future__ import annotations

from collections.abc import Iterable

from omegaconf import OmegaConf

__all__ = ["observes", "register_resolvers"]


def observes(observations: Iterable[str] | None, name: str) -> bool:
    """Whether ``agent.observations`` lists ``name``.

    Args:
        observations: The agent's observation names, or None for none.
        name: The observation to look for (e.g. ``flow``).

    Returns:
        True when ``name`` is among ``observations``.
    """
    return name in [str(item) for item in observations or []]


def register_resolvers() -> None:
    """Register ``${observes:<observations>,<name>}`` (idempotent)."""
    if not OmegaConf.has_resolver("observes"):
        OmegaConf.register_new_resolver("observes", observes)
