"""Tests for the actuation subsystem.

- ``hw/``   MyActuator CAN driver (protocol, config, fake-bus runtime,
  live-device smoke tests)
- ``sim/``  Simulated actuator commands and controller logic

Cross-backend contracts live at this level: the Actuator API contract
(``test_actuator_contract.py``), launcher configuration
(``test_actuator_launcher.py``), and config validation across all
backends (``test_config_validation.py``).
"""
