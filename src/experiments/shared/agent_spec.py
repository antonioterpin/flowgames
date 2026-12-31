"""Shared agent-type → launcher-name mapping for single-agent experiments.

The per-setup PPO/SAC/Dreamer builders have setup-specific signatures
(different obs shapes, different ``action_dim`` handling) so they stay in
each setup. Only the dispatch from the ``agent=`` Hydra option to the
launcher name lives here.
"""

from __future__ import annotations

_AGENT_LAUNCHERS: dict[str, str] = {
    "ppo": "launch_ppo_agent",
    "sac": "launch_sac_agent",
    "dreamer": "launch_dreamer_agent",
    "pontryagin": "launch_pontryagin_agent",
    "oracle": "launch_oracle_agent",
}


def resolve_agent_launcher(agent_type: str) -> str:
    """Return the launcher function name for an agent type.

    Args:
        agent_type: Agent-type key (e.g. ``"ppo"`` or ``"dreamer"``).

    Returns:
        The launcher function name registered for ``agent_type``.

    Raises:
        ValueError: On an unknown agent type.
    """
    try:
        return _AGENT_LAUNCHERS[agent_type]
    except KeyError as e:
        raise ValueError(f"Unknown agent_type: {agent_type!r}") from e
