"""Shared YAML configs and Hydra config groups for FlowGames experiments.

Houses node template YAMLs (``myactuator.yaml``, ``torque_sensor.yaml``)
and Hydra config groups (``cylinders``, ``propellers``) reused across
experiments. Experiments add ``pkg://experiments.common.configs`` to
their Hydra search path to pick up the config groups.
"""
