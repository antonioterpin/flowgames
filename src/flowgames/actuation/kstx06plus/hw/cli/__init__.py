"""Operator tool for the KSTX06plus joints.

Run it as ``python -m flowgames.actuation.kstx06plus.hw.cli <command>``. It
is for the jobs that need a person at the setup, never during a run: it
takes the operator lock on the bus, so a run refuses to start while it is
open, and it is refused while a run is going. Its passive side,
:class:`~flowgames.actuation.kstx06plus.hw.cli.bus.JointBus`, listens and
changes a joint's settings without ever activating it.
"""

from .cli import build_parser, main

__all__ = ["build_parser", "main"]
