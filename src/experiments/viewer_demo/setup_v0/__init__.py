"""Setup-v0 viewer demo: every node on the bus, streamed to the browser.

Specializes the shared :mod:`experiments.viewer_demo.shared` assembly with the
v0 hardware (one Maxon-driven cylinder, a torque sensor, the PIV camera) plus a
sinusoidal agent commanding the cylinder. ``run.py`` is the entry point; the
same command runs against simulation or real hardware (``FLOWGAMES_SIM`` selects
the backend) and ``viewer=true`` taps the bus into the viewer.
"""
