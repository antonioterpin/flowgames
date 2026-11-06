---
description: Keeping the test suite honest -- automatic gates, mutation testing, periodic review
---

# Test-suite health workflow

Assertions that cannot fail, tests that only pass in one order, modules
that arrive with no tests, docs that name files nobody kept: none of these
turn a test run red, so they accumulate until someone audits the suite.
This page describes the gates that detect each class automatically, and the
two checks that still need a person.

## What runs automatically

| Gate | When | Catches |
|---|---|---|
| `assert-messages` hook | every commit | `assert` statements with no message, in `src/` or `tests/` |
| ruff `PT` rules | every commit | `pytest.raises` without `match`, parametrize/fixture style |
| `tests/repo/test_docs_test_tree.py` | every test run | `docs/tests/` and the test tree describing each other |
| `pytest -p randomly` | pre-push, and CI on every PR | Order dependence and leaked global state |
| `patch-coverage` | pre-push, and CI on every PR | Changed lines in `src/flowgames` with no test |

The commit-stage hooks run locally and again in the code-style CI job,
which installs pre-commit alone; that is why the scanners under `scripts/`
use only the standard library.

The last two gates run locally as pre-push hooks
(`uv run pre-commit run --hook-stage pre-push --all-files`) and in CI.
The local hook runs the full default suite. Pull requests to `main` run the
fast tier, excluding tests marked `slow`. Adding the `full-tests` label runs
the full suite on that PR. Pushes to `main` and the nightly 03:00 UTC job also
run the full suite; manual workflow runs offer a `fast` or `full` choice.
Existing opt-in gates for hardware, integration, training and soak tests
still apply. Documentation-only PRs keep running the repository guards.

CI runs one pytest worker per logical CPU and groups tests by module or class
with `--dist loadscope`, so expensive module fixtures run once. Workers use
separate logging sockets and process registries. Both tiers retain randomized
ordering, coverage reports and the same patch-coverage threshold.

### Faster local runs

Choose a worker count that fits the machine's memory:

```bash
uv run pytest -p randomly -n 4 --dist loadscope --durations=30 -m "not slow"
```

Omit `-m "not slow"` for the full default suite, or use `-n 0` to reproduce a
failure serially. The real quieting collection/training pipeline belongs to
the slow tier; its complete regression cases remain in full runs.

CI persists JAX compilations between runs, keyed by CPU model and `uv.lock`.
Dependency changes start a new cache. Every compilation is eligible, and
there is no LRU size cap that would serialize parallel workers on eviction
locks. To reuse compilations locally, select a cache directory:

```bash
JAX_COMPILATION_CACHE_DIR=/tmp/flowgames-jax-cache \
JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0 \
JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=0 \
uv run pytest -n 4 --dist loadscope --durations=30
```

### Assert messages

`scripts/check_assert_messages.py` reports every `assert` under `src/` and
`tests/` that carries no message. Every assert in the repository has one,
so there is no allowance and no exception list. Third-party code (the
DreamerV3 submodule under `third_party/`) lies outside the scanned roots.

In a test, the message should say which contract broke rather than which
values differed; pytest already prints the values. `f"expected {y}, got
{x}"` repeats the failure output, while `"An empty command must give empty
feedback"` tells the reader what the test covers.

In library code the assert is a runtime precondition. Its traceback shows
only the expression, so `assert state is not None` reports which name was
empty but not which invariant was supposed to hold. The message carries
that: `"dashboard state is None in api_state"`.

### Random order

pytest-randomly is installed but disabled by default, so `uv run pytest`
keeps a stable order and a failure reproduces by re-running the same
command. The pre-push hook and the CI job pass `-p randomly`, which
shuffles the order and prints the seed:

```bash
# Reproduce a shuffled failure with the seed the gate printed.
uv run pytest -p randomly --randomly-seed=1234567890
```

A test that passes in collection order and fails shuffled is leaking state:
a module global, a monkeypatch undone only on teardown, a session fixture
mutated in place. Fix the leak rather than pinning the order.

### Patch coverage

`scripts/check_patch_coverage.py` scores the lines the branch changed
against `origin/main`, using the `coverage.xml` that the `pytest` run
writes, and fails under 80%. Only files present in the coverage report
count, so changes to tests, scripts, or docs are not scored.

The report also carries `src/experiments`, but only so its numbers show
up in coverage output: the gate passes `--exclude` for that tree and
scores `src/flowgames` alone. Widening the gate to experiments is a
separate decision, because it would hold experiments changes to the
80% bar the moment it lands.

To see the report without pushing:

```bash
uv run pytest
uv run scripts/check_patch_coverage.py
```

## Mutation testing (manual)

Mutation testing detects an assertion that cannot fail: it edits the source
under test and reports which edits the suite failed to notice. A surviving
mutant marks a behavior that no test pins.

It is too slow to gate a push, so run it on one subsystem at a time -- after
rewriting a module's tests, or as an occasional audit. mutmut is not a dev
dependency; pull it in for the run:

```bash
# One subsystem: mutate it, and run only the tests that cover it.
uv run --with mutmut mutmut run "flowgames.viewer.*"

uv run --with mutmut mutmut results          # verdict per mutant
uv run --with mutmut mutmut show <mutant>    # the diff that survived
uv run --with mutmut mutmut browse           # interactive results
```

`[tool.mutmut]` in `pyproject.toml` sets the source paths and disables
coverage for the inner runs. mutmut copies the tree into `mutants/`
(git-ignored) and works there, so the checkout is untouched.

A `survived` verdict means the suite accepted a changed behavior. That is
either a missing test or an equivalent mutant, and telling the two apart is
the reader's job.

`flowgames.utils` contains an equivalent-mutant example. The `align_to_period_grid`
guard mutated from `start_time >= now` to `start_time > now` survives and
always will: at `start_time == now` the arithmetic branch computes
`start_time + period * ceil(0 / period)`, which is `start_time`, so the
mutant is equivalent.

## Periodic review

The gates above check whether the suite runs. They cannot check how it is
written: a test asserting what a mock was told to return, a fixture copied
into four files, a folder that does not mirror the package it covers.
Those pass every gate, and only a reader finds them.

`.github/workflows/test-suite-review.yaml` opens an issue on the first day
of each quarter with
[the checklist](../../.github/test-suite-review-checklist.md): assertions
that cannot fail, mirror structure, duplicated fixtures, determinism,
untested modules, and whether the test docs still describe what each file
covers. It opens nothing while a previous review issue is still open, so a
pass that spans a quarter boundary continues instead of being duplicated.

Work the checklist against the current tree and file what it finds as
separate issues, one per class of finding, so each can be fixed and closed
independently. `workflow_dispatch` starts a pass early, for example after a
burst of test-writing.

For a single pull request, `/code-review ultra` covers the same ground on
the diff.
