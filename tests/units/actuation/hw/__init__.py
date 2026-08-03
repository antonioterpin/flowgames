"""Tests for the MyActuator CAN driver.

Protocol serialization, config validation, and runtime behavior against
a fake CAN bus all run without hardware. Only
``test_myactuator_hardware.py`` needs a live device; it is auto-skipped
when no Kvaser interface is detected.
"""
