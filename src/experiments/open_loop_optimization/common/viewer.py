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
from flowgames.settings import RUN_ON_HARDWARE

VIEWER_AGENT_ID: str = "viewer"

_LAUNCH_FN_NAME: str = "launch_viewer_agent"
# The environment scores every complete observation, the viewer's included;
# no team total is fed from it.
_REWARD_KEY: str = f"{VIEWER_AGENT_ID}__zero_reward"

__all__ = ["VIEWER_AGENT_ID", "add_viewer_agent", "rpm_scales"]


def rpm_scales(max_rpm: float) -> tuple[float, float]:
    """Scales putting a command and its feedback on one RPM axis, in order.

    The agents command in normalized units while the motors report RPM, so
    the command is scaled up by the motor's cap and the feedback is left as
    it arrives. In simulation the actuators echo the normalized command as
    their feedback, so it takes the same scaling as the command and the two
    lines coincide (this is what the hardware dashboard does in code).

    Args:
        max_rpm: The motor's ``max_actuation_speed``, i.e. the RPM its
            normalized command is scaled against.

    Returns:
        The ``(command, feedback)`` series scales.
    """
    return max_rpm, (1.0 if RUN_ON_HARDWARE else max_rpm)


def add_viewer_agent(
    viewer_config: str | dict[str, Any],
    *,
    process_configs: dict[str, dict[str, Any]],
    launcher_fns: dict[str, Callable[..., Any]],
    reward_fns: dict[str, Callable[[FlowGamesEnvironmentState], float]],
    reward_fn_keys: dict[str, str],
) -> list[str]:
    """Add the viewer to a trial's configs and return its observation spec.

    Args:
        viewer_config: Viewer config -- a path, or the dict a setup's
            ``build_viewer_config`` assembled -- naming the panels to serve.
        process_configs: Trial process configs; the viewer process is added.
        launcher_fns: Trial launcher registry; the viewer launcher is added.
        reward_fns: Trial reward registry; the viewer's zero reward is added.
        reward_fn_keys: Agent id to reward key; the viewer's entry is added.

    Returns:
        The topics the viewer's config plots, as its observation spec.
    """
    # the viewer pulls in flask/cv2; import only when wiring the viewer
    from flowgames.viewer.app import (  # noqa: PLC0415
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
