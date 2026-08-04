"""Setup-v1 viewer demo: every node on the bus, streamed to the browser.

Specializes the shared :mod:`experiments.viewer_demo.common` assembly with the
v1 hardware -- MyActuator CAN motors on one channel (spinning cylinders and
propellers, laid out by ``configs/motors.yaml``) plus the PIV camera and
laser -- driven by a single sinusoidal agent with per-motor parameters.
``run.py`` is the entry point; the same command runs against simulation or real
hardware (``FLOWGAMES_SIM`` selects the backend) and ``--viewer`` taps the bus
into the viewer.
"""
