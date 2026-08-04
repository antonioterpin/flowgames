---
description: Keeping the test suite honest — automatic gates, mutation testing, periodic review
---

# Test-suite health workflow

A suite rots quietly. Assertions that cannot fail, tests that only pass in
one order, modules that arrive with no tests, docs that describe files
nobody kept — none of them turn a run red, so an audit is the only thing
that finds them. This page lists the gates that catch each class
automatically, and the two checks that still need a person.

## What runs automatically

| Gate | When | Catches |
|---|---|---|
| `assert-messages` hook | every commit | `assert` statements with no message, in `src/` or `tests/` |
| ruff `PT` rules | every commit | `pytest.raises` without `match`, parametrize/fixture style |
| `tests/repo/test_docs_test_tree.py` | every test run | `docs/tests/` and the test tree describing each other |
| `pytest -p randomly` | pre-push, and CI on every PR | Order dependence and leaked global state |
| `patch-coverage` | pre-push, and CI on every PR | Changed lines in `src/flowgames` with no test |

The commit-stage hooks run locally and again in the code-style CI job, which
installs pre-commit alone — which is why the scanners under `scripts/` are
stdlib-only.

The last two run twice on purpose. Locally they are the pre-push hooks
(`uv run pre-commit run --hook-stage push --all-files`), where the answer
arrives before the push. In CI they run again on every pull request to
`main`, because a hook can be skipped and a pull request cannot. Both
invoke the same commands, so the verdicts cannot disagree.

Pull requests only: a push to a work-in-progress branch pays for nothing,
while the merge into `main` is the moment the answer has to be right. The
job takes well under a minute — most of it preparing the dependency tree,
which `setup-uv`'s cache keeps warm.

### Bare asserts

`scripts/check_assert_messages.py` reports every `assert` under `src/` and
`tests/` that carries no message. Every assert in the repository has one,
so the rule is absolute: no allowance, no exception list. Only vendored
third-party code is exempt, since its asserts are not ours to rewrite.

In a test, a useful message says which contract broke, not which values
differed — pytest already prints the values. `f"expected {y}, got {x}"`
adds nothing to the failure output; `"An empty command must give empty
feedback"` tells the reader what the test was for.

In shipped code the message matters more, not less. There the assert is a
runtime precondition, and when it fires in a running node the traceback
shows the expression and nothing else — `assert state is not None` says
which name was empty but never which invariant was supposed to hold, so
the message carries it: `"dashboard state is None in api_state"`.

### Random order

pytest-randomly is installed but off by default, so `uv run pytest` keeps a
stable order and a failure reproduces by re-running the same command. The
pre-push hook passes `-p randomly`, which shuffles and prints the seed:

```bash
# Reproduce a shuffled failure with the seed the gate printed.
uv run pytest -p randomly --randomly-seed=1234567890
```

A test that passes ordered and fails shuffled is leaking state — a module
global, a monkeypatch undone only on teardown, a session fixture mutated in
place. Fix the leak; do not pin the order.

### Patch coverage

`scripts/check_patch_coverage.py` scores the lines this branch changed
against `origin/main`, using the `coverage.xml` the pre-push `pytest` hook
just wrote, and fails under 80%. Only files in the coverage report count,
so changes to tests, scripts, or docs pass silently.

To see the report without pushing:

```bash
uv run pytest
uv run scripts/check_patch_coverage.py
```

## Mutation testing (by hand)

Mutation testing is the only tool that finds an assertion which cannot
fail: it edits the source under test and reports which edits the suite
failed to notice. A surviving mutant is a behavior no test pins.

It is too slow to gate a push, so run it on one subsystem at a time — when
you have rewritten a module's tests, or as an occasional audit. mutmut is
not a dev dependency; pull it in for the run:

```bash
# One subsystem: mutate it, and run only the tests that cover it.
uv run --with mutmut mutmut run "flowgames.viewer.*"

uv run --with mutmut mutmut results          # verdict per mutant
uv run --with mutmut mutmut show <mutant>    # the diff that survived
uv run --with mutmut mutmut browse           # interactive results
```

`[tool.mutmut]` in `pyproject.toml` sets the source paths and turns
coverage off for the inner runs. mutmut copies the tree into `mutants/`
(git-ignored) and works there, so it never touches the checkout.

Read the results as a list of questions, not defects. `survived` means the
suite accepted a changed behavior; whether that is a missing test or an
equivalent mutant is yours to decide.

`flowgames.utils` shows both. `align_to_period_grid`'s guard mutated from
`start_time >= now` to `start_time > now` survives, and it always will:
at `start_time == now` the arithmetic branch computes
`start_time + period * ceil(0 / period)`, which is `start_time` again — the
mutant is equivalent, and the answer is to move on. `flag_to_bool`'s
mutants also survive, and there the reading is the opposite: nothing in
the suite calls it at all.

## Periodic review

Every gate above answers a question about whether the suite *runs*. The
defects it cannot see are the ones about how the suite is *written*: a test
asserting what a mock was told to return, a fixture copied into four files,
a folder that has stopped mirroring the package it covers. All of them pass
green, so only a reader finds them.

A reader on a schedule, not on memory. `.github/workflows/test-suite-review.yaml`
opens an issue on the first day of each quarter carrying
[the checklist](../../.github/test-suite-review-checklist.md)
— assertions that cannot fail, mirror structure, duplicated fixtures,
determinism, untested modules, and whether the test docs still say
something true. It opens nothing while a previous review is still open, so
an unfinished pass is extended rather than forked.

Work the checklist against the current tree and file what it finds as
separate issues, one per class, so each can be fixed and closed on its own
instead of becoming a single unbounded cleanup. `workflow_dispatch` starts
a pass early — after a burst of test-writing, say.

For a single pull request, `/code-review ultra` covers the same ground on
the diff.
