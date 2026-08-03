"""Tests for the actuation subsystem.

- ``hw/``   MyActuator CAN driver (protocol, config, fake-bus runtime,
  bus and channel discovery, live-device smoke tests)
- ``sim/``  Simulated actuator commands

Cross-backend contracts live at this level: the Actuator API contract
(``test_actuator_contract.py``), launcher configuration
(``test_actuator_launcher.py``), the actuation controller
(``test_controller.py``), and config validation across all backends
(``test_config_validation.py``).
"""
