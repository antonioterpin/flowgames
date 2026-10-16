"""Tests for the lift/drag load cell subsystem.

Backend-independent pieces live at this level: the ``LoadCellConfig``
validation, the factory that picks the load cell, and the publisher
node that turns its readings into the value a run publishes.

- hw/   Hardware load cell (CAN node 108): protocol and driver
"""
