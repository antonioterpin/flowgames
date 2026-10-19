"""Launcher function registry for foil_control (setup_v1)."""

from collections.abc import Callable

from flowgames.actuation import launch_actuator
from flowgames.loadcell.load_cell_launcher import launch_load_cell

launcher_fns: dict[str, Callable[..., None]] = {
    "launch_actuator": launch_actuator,
    "launch_load_cell": launch_load_cell,
}
