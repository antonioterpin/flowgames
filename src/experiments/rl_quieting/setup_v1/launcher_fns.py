"""Launcher function registry for rl_quieting (setup_v1).

The setup's shared registry: actuators, camera, torque sensor, the identity
filter bank, and the RL agents.
"""

from experiments.shared.launcher_fns import launcher_fns

__all__ = ["launcher_fns"]
