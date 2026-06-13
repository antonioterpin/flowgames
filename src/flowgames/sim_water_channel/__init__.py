"""Module for SimWaterChannel environment.

This module exposes the public API for launching a simulated water-channel
environment in FlowGames. It conditionally selects the appropriate launcher
based on the global runtime configuration:

- When running on real hardware (`RUN_ON_HARDWARE=True`), the launcher is
  replaced with a no-op to avoid starting the simulator.
- Otherwise, the simulated water-channel process is launched.

The no-op launcher is safe to call: if invoked, it immediately exits.
"""

from flowgames.settings import RUN_ON_HARDWARE
from flowgames.sim_water_channel.channel_launcher import (
    launch_sim_water_channel as _launch_sim_water_channel,
)
from flowgames.sim_water_channel.channel_launcher import (
    launch_sim_water_channel_noop,
)
from flowgames.sim_water_channel.utils import REQUIRED_CONFIG_KEYS

# Public API symbol (the thing users import)
if RUN_ON_HARDWARE:
    launch_sim_water_channel = launch_sim_water_channel_noop
else:
    launch_sim_water_channel = _launch_sim_water_channel

__all__ = [
    "REQUIRED_CONFIG_KEYS",
    "launch_sim_water_channel",
]
