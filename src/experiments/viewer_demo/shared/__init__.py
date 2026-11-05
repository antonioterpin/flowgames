"""Reusable assembly for the viewer demo.

The demo runs every component node (vision, an actuator, a torque sensor) on the
bus under a :class:`~flowgames.environment.env.FlowGamesEnvironment`, with a
sinusoidal agent commanding the actuator and an optional browser viewer tapping
the bus. The torque sensor publishes its reading, the actuator publishes the
feedback for the agent's command, and the camera publishes a PIV image pair plus
an estimated flow field. ``FLOWGAMES_SIM`` selects each node's backend, so the
same assembly runs identically against simulation or hardware; ``setup_v0`` /
``setup_v1`` differ only in the component list they pass in.

It carries no ``simulation`` block, so the env skips its ``sim_water_channel``
injection and the nodes run independently rather than through a coupled channel
model -- the demo verifies the plumbing (bus, agent loop, viewer), not flow
physics, so it uses a zero reward and no reset sequence.
"""

from __future__ import annotations

from experiments.viewer_demo.shared.assemble import (
    PULL_HEADROOM,
    AgentSpec,
    ComponentSpec,
    pull_hz_for,
    run_demo,
)
from experiments.viewer_demo.shared.vision import (
    FLOW_TOPIC,
    IMAGES_TOPIC,
    load_piv_camera_config,
)

__all__ = [
    "FLOW_TOPIC",
    "IMAGES_TOPIC",
    "PULL_HEADROOM",
    "AgentSpec",
    "ComponentSpec",
    "load_piv_camera_config",
    "pull_hz_for",
    "run_demo",
]
