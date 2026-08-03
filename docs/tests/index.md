# Test suite documentation

```{toctree}
:maxdepth: 2
:hidden:

overview
units/index
repo
benchmarks
diagnostics
```

FlowGames includes comprehensive unit and integration tests for all subsystems.

- [overview.md](overview.md) — Test structure, organization, and how to run tests
- [units/index.md](units/index.md) — Unit test documentation by subsystem
- [repo.md](repo.md) — Repository-hygiene guards that mirror no source package
- [benchmarks.md](benchmarks.md) — Timing budgets, gated behind the `benchmark` marker
- [diagnostics.md](diagnostics.md) — Manual diagnostics, node validation, soak tests, and the `test_*.py` naming contract

For testing policy and best practices, see [docs/standards/testing.md](../standards/testing.md).
