"""Hardware diagnostics for FlowGames.

Operator-run scripts that exercise one physical device each (torque sensor,
actuators, camera + laser) plus the web dashboard. Not collected by pytest;
run them as modules, e.g. ``python -m tests.hw_diagnostics.torque_sensor``.
Shared script conventions live in ``tests.hw_diagnostics._harness``.
"""
