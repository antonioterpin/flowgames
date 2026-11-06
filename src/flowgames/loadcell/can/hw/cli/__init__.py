"""Operator tool for the lift/drag load cell.

Run it as ``python -m flowgames.loadcell.can.hw.cli <command>``. It is for the
jobs that need a person at the setup, never during a run: it takes the
operator lock on the bus, so a run refuses to start while it is open, and
it is refused while a run is going.
"""

from .cli import build_parser, main

__all__ = ["build_parser", "main"]
