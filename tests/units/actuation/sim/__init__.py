"""Tests for simulated actuator behavior.

Covers command semantics (set/get speeds, shape validation, defensive
copying) and controller state machine logic (retry, stop, delegation).
Config validation lives one level up in ``test_config_validation.py``.
"""
