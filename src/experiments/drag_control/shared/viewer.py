"""Browser-viewer wiring shared by the drag_control setups.

``viewer=true`` serves the browser viewer for the run. The viewer
registers as one more agent on the environment: async on observations
and actions, so it never joins a barrier the training agent steps on,
and non-acting, so it never advances an episode. It displays what the
environment already holds -- the measurements it subscribes to and the
actions it caches as it dispatches them -- so the run's network gains no
node and no connection (see :mod:`experiments.shared.viewer`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from experiments.shared.viewer import VIEWER_AGENT_ID, add_viewer_agent

__all__ = ["maybe_add_viewer"]

_RewardFn = Callable[..., float]


def maybe_add_viewer(
    viewer_config: dict[str, Any] | None,
    *,
    process_configs: dict[str, dict[str, Any]],
    launcher_fns: Mapping[str, Callable[..., Any]],
    reward_fns: Mapping[str, _RewardFn],
) -> tuple[
    dict[str, Callable[..., Any]],
    dict[str, _RewardFn],
    list[str] | None,
    str | None,
]:
    """Optionally register the viewer agent for a drag_control run.

    The launcher and reward registries the setups expose are module-level
    and shared by every run of the process (a multirun executes its jobs
    in-process), so the viewer is registered on per-run copies and the
    originals are never mutated.

    Args:
        viewer_config: The built viewer config, or ``None`` to run
            without a viewer.
        process_configs: Per-process configs; gains the viewer process.
        launcher_fns: The setup's launcher registry (copied, not
            mutated).
        reward_fns: The setup's reward registry (copied, not mutated).

    Returns:
        Tuple of the run's launcher registry, the run's reward registry,
        the viewer's observation spec, and the viewer's reward key --
        the last two ``None`` when ``viewer_config`` is ``None``.
    """
    launcher_registry: dict[str, Callable[..., Any]] = dict(launcher_fns)
    reward_registry: dict[str, _RewardFn] = dict(reward_fns)
    if viewer_config is None:
        return launcher_registry, reward_registry, None, None
    reward_fn_keys: dict[str, str] = {}
    viewer_obs_spec = add_viewer_agent(
        viewer_config,
        process_configs=process_configs,
        launcher_fns=launcher_registry,
        reward_fns=reward_registry,
        reward_fn_keys=reward_fn_keys,
    )
    return (
        launcher_registry,
        reward_registry,
        viewer_obs_spec,
        reward_fn_keys[VIEWER_AGENT_ID],
    )
