"""Base hardware configs shared across FlowGames experiments.

Holds the base YAML for every hardware device, regardless of which setup
currently drives it: ``maxon.yaml`` and ``apisqueen.yaml`` (serial,
setup_v0), ``myactuator.yaml`` (CAN, setup_v1), ``kstx06plus.yaml`` and
``load_cell.yaml`` (CAN, the morphing foil), ``torque_sensor.yaml``, and the
``cylinders`` / ``propellers`` Hydra groups.

A hardware config describes a device, not a setup, so every device base
config lives here together: a setup is just a collection of experiments for
one setup, and an experiment composes whatever devices it needs (a future
experiment could drive the Maxon motor and the MyActuators at once). One
folder lets experiments mix and match freely instead of hunting through
per-setup folders. Agent-driven experiments pick these up via the
``pkg://experiments.shared.configs`` Hydra search path; grid experiments load
them by path.
"""
