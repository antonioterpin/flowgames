"""Quieting simulation and Goggles data collection."""

import os

# The channel, camera and actor share the selected GPU. Each process must
# allocate on demand instead of reserving most of the device at startup.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
