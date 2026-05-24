# Unit Tests

```{toctree}
:maxdepth: 2
:hidden:

environment
environment-fsm
actuation
torque-sensor
vision
experiments
```

| Subsystem | Document |
|-----------|----------|
| [Environment](environment.md) | FSM initialization, action/observation handling, thread safety |
| [FSM — Finite State Machine](environment-fsm.md) | Detailed FSM behavior, full cycles, lock overhead |
| [Actuation](actuation.md) | CAN protocol, device drivers, hardware smoke tests |
| [Torque Sensor](torque-sensor.md) | GSV3 hardware sensor, simulated sensor, publisher |
| [Vision](vision.md) | Camera configuration, factory pattern, singleton behavior |
| [Experiments](experiments.md) | Open-loop-optimization solver registry and GridSolver |
