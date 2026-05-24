# Experiments unit tests

`tests/units/experiments/` covers the experiment-orchestration code in
`src/experiments/` (not the hardware it drives).

## open_loop_optimization / solvers

| File | Covers |
|------|--------|
| `solvers/test_solver_registry.py` | `SOLVERS` / `SOLVER_CONFIGS` cover the same names; registry keys equal each solver's `name`; `IMPLEMENTED_SOLVERS` is a subset of the registry; the Optuna* scaffolds are registered but excluded from `IMPLEMENTED_SOLVERS` and still raise `NotImplementedError` if invoked. |
| `solvers/test_grid_solver.py` | Full Cartesian enumeration; trial ids are deterministic regardless of `params` insertion order; JSONL log includes per-trial `extra` status (so a crashed/hung trial is distinguishable from a bad point); `direction` selects max vs min; missing `objective_team` yields a `None` objective; `GridSolverConfig` rejects an invalid `direction`. |

The solvers are pure orchestration (they shell out to `run_one` via an
injected `Evaluator`), so these tests use a fake evaluator and never
spawn a subprocess or touch hardware.
