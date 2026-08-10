# Benchmarks

`tests/benchmarks/` holds tests that assert a **timing budget** rather
than a behavior. They are collected like any other test, but everything
under the folder is auto-marked `benchmark` by `tests/conftest.py` and
skipped unless the marker is selected:

```bash
uv run pytest -m benchmark --no-cov
```

A blanket `uv run pytest` therefore never times anything -- a threshold
measured on a loaded machine or the wrong accelerator reports noise, not
a regression. The scheduled [benchmarks
workflow](https://github.com/antonioterpin/flowgames/actions/workflows/benchmarks.yaml)
runs the marker to catch bitrot in the benchmark code paths.

Each benchmark pins its own config under `tests/benchmarks/configs/`, so
the workload it measures cannot drift when an unrelated config is tuned.

| File | What it measures |
|---|---|
| `test_flow_estimator_latency.py` | The jitted flowgym flow estimate runs under the latency threshold on the workload its pinned config sets. GPU target; **skipped** on a CPU-only jax install (run with the `cuda13` extra). |

The estimator itself is built through `tests/support/flow_estimator.py`,
shared with the sim-mode PIV diagnostic so both exercise one
implementation.
