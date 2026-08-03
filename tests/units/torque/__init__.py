"""Tests for the torque sensing subsystem.

Backend-independent pieces live at this level: the shared
``TorqueSensorConfig`` validation, the publisher, and the launcher.

- hw/   Hardware torque sensor (GSV3) communication and timing
- sim/  Simulated torque sensor and its read loop
"""
