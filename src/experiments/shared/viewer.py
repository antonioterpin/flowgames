"""Browser-viewer wiring shared by the experiments.

``viewer=true`` serves the browser viewer for a run (for every trial, in an
open-loop sweep). The run registers it as one more agent on its
environment: async on observations and actions, so it stays out of the
barriers the agents synchronize on, and non-acting, so it never advances an
episode. It displays what the environment already holds -- the
measurements it subscribes to, and the agent actions it caches as it
dispatches them -- so the run's network gains no node and no connection.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

import goggles as gg

from experiments.shared.motor_layout import MotorLayout
from experiments.shared.rewards import reward_zero
from flowgames.actuation.units import overlay_scales
from flowgames.agents.types import ObservationSpec
from flowgames.environment.state import FlowGamesEnvironmentState

VIEWER_AGENT_ID: str = "viewer"

_LAUNCH_FN_NAME: str = "launch_viewer_agent"
_REWARD_KEY: str = f"{VIEWER_AGENT_ID}__zero_reward"

__all__ = [
    "VIEWER_AGENT_ID",
    "add_viewer_agent",
    "maybe_add_viewer",
    "motor_layout_panels",
    "select_viewer_views",
]


def select_viewer_views(
    config: Mapping[str, Any], views: Sequence[str]
) -> dict[str, Any]:
    """Compose named panel and stream groups in the requested order.

    Args:
        config: Viewer settings with a ``views`` mapping. Each named group
            supplies ``panels``, ``streams``, or both.
        views: Names to include, in display order; an empty list shows none.

    Returns:
        An independent viewer config with the selected panels and streams.

    Raises:
        ValueError: If a view is unknown or selected more than once.
    """
    result = deepcopy(dict(config))
    available = result.pop("views", {})
    unknown = set(views) - set(available)
    if unknown:
        raise ValueError(f"Unknown viewer views: {sorted(unknown)}.")
    if len(set(views)) != len(views):
        raise ValueError("Viewer views must not contain duplicates.")
    for kind in ("panels", "streams"):
        result[kind] = list(result.get(kind) or [])
        for name in views:
            result[kind].extend(available[name].get(kind) or [])
    return result


def add_viewer_agent(
    viewer_config: str | dict[str, Any],
    *,
    process_configs: dict[str, dict[str, Any]],
    launcher_fns: dict[str, Callable[..., Any]],
    reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]],
    reward_fn_keys: dict[str, str],
) -> ObservationSpec:
    """Add the viewer to an experiment and return its observation spec."""
    from flowgames.viewer.app import (  # noqa: PLC0415 - viewer is optional
        build_stream_config,
        launch_viewer_agent,
    )

    process_configs[VIEWER_AGENT_ID] = {
        "type": "agent",
        "launch_fn_name": _LAUNCH_FN_NAME,
        "config": {
            "agent_id": VIEWER_AGENT_ID,
            "viewer_config": viewer_config,
        },
    }
    launcher_fns[_LAUNCH_FN_NAME] = launch_viewer_agent
    reward_fns[_REWARD_KEY] = reward_zero
    reward_fn_keys[VIEWER_AGENT_ID] = _REWARD_KEY

    config = (
        gg.load_configuration(viewer_config)
        if isinstance(viewer_config, str)
        else viewer_config
    )
    return [
        {"topic": topic, "include_age": False}
        for topic in sorted(build_stream_config(config).topics)
    ]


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
    ObservationSpec | None,
    str | None,
]:
    """Optionally register the viewer agent for a single-agent run.

    The launcher and reward registries a setup exposes may be module-level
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


def motor_layout_panels(
    layout: MotorLayout,
    *,
    action_topic: str,
    speed_topic: str,
    env_node: str,
    motors_node: str,
) -> list[dict[str, Any]]:
    """One viewer panel per motor of a setup-v1 layout.

    The agent's width-``n_cylinders`` action is applied positionally, so
    a cylinder command is always attributable: cylinder panels overlay
    the commanded speed on the measured one, both on an RPM axis (see
    :func:`overlay_scales`). The trailing propeller channels are never
    commanded during an episode -- the reset baseline holds them -- so
    their panels plot the measured speed alone, which makes a propeller
    drifting off its baseline directly visible.

    Args:
        layout: Resolved motor layout whose motors each get a panel.
        action_topic: The agent's commanded-speed topic (held by the env).
        speed_topic: The motor node's measured-speed topic.
        env_node: The environment's node name.
        motors_node: The motor node's name.

    Returns:
        The panels, in the layout's motor order.
    """
    panels: list[dict[str, Any]] = []
    for position, motor_id in enumerate(layout.motor_ids):
        is_cylinder = position < layout.n_cylinders
        cmd_scale, fb_scale = overlay_scales(
            layout.max_actuation_speed[position]
        )
        series: list[dict[str, Any]] = []
        if is_cylinder:
            series.append(
                {
                    "label": "commanded",
                    "topic": action_topic,
                    "kind": "feedback",
                    "index": position,
                    "scale": cmd_scale,
                    "node": env_node,
                }
            )
        series.append(
            {
                "label": "measured",
                "topic": speed_topic,
                "kind": "feedback",
                "index": position,
                "scale": fb_scale,
                "node": motors_node,
            }
        )
        kind = "cylinder" if is_cylinder else "propeller"
        panels.append(
            {"name": f"{kind} {motor_id}", "unit": "rpm", "series": series}
        )
    return panels
