"""Browser-viewer wiring shared by the open_loop_optimization setups.

``viewer=true`` turns the viewer on for every trial of a sweep. A trial
registers it as one more agent on its environment: async on observations and
actions, so it stays out of the barriers the teams synchronize on, and
non-acting, so it never advances an episode. It displays what the environment
already holds -- the measurements it subscribes to, and the agent actions it
caches as it dispatches them -- so the trial's network gains no node and no
connection.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import goggles as gg

from experiments.shared.rewards import reward_zero
from flowgames.environment.state import FlowGamesEnvironmentState

VIEWER_AGENT_ID: str = "viewer"

_LAUNCH_FN_NAME: str = "launch_viewer_agent"
_REWARD_KEY: str = f"{VIEWER_AGENT_ID}__zero_reward"

__all__ = ["VIEWER_AGENT_ID", "add_viewer_agent"]


def add_viewer_agent(
    viewer_config: str | dict[str, Any],
    *,
    process_configs: dict[str, dict[str, Any]],
    launcher_fns: dict[str, Callable[..., Any]],
    reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]],
    reward_fn_keys: dict[str, str],
) -> list[str]:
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
    return sorted(build_stream_config(config).topics)
