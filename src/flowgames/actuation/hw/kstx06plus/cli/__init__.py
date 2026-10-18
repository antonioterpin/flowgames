"""Operator tool for the KSTX06plus joints.

It is for the jobs that need a person at the setup, never during a run: it
takes the operator lock on the bus, so a run refuses to start while it is
open, and it is refused while a run is going. Its passive side,
:class:`~flowgames.actuation.hw.kstx06plus.cli.bus.JointBus`, listens and
changes a joint's settings without ever activating it.
"""
