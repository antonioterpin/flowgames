"""Setup-v1 viewer demo: every node on the bus, streamed to the browser.

Specializes the shared :mod:`experiments.common.viewer_demo` assembly with the
v1 hardware -- six MyActuator CAN motors on one channel (three spinning
cylinders, ids 1-3, and three propellers, ids 30-32) plus the PIV camera and
laser -- driven by a single sinusoidal agent with per-motor parameters.
``run.py`` is the entry point; the same command runs against simulation or real
hardware (``FLOWGAMES_SIM`` selects the backend) and ``--viewer`` taps the bus
into the viewer.
"""
