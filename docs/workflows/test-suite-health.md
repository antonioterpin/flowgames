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
| `assert-messages` hook | every commit | Bare `assert` statements added to `tests/` |
| ruff `PT` rules | every commit | `pytest.raises` without `match`, parametrize/fixture style |
| `tests/repo/test_docs_test_tree.py` | every test run | `docs/tests/` and the test tree describing each other |
| `pytest -p randomly` | every push | Order dependence and leaked global state |
| `patch-coverage` hook | every push | Changed lines in `src/flowgames` with no test |

The push-stage gates are what `uv run pre-commit run --hook-stage push
--all-files` runs; the commit-stage ones also run in the code-style CI job.

### Bare asserts

`scripts/check_assert_messages.py` counts the message-free asserts in each
test file and compares them against `scripts/assert_message_baseline.txt`.
A file over its allowance fails; a file the baseline does not mention is
allowed none. When the tree improves, the hook rewrites the baseline to the
lower counts and fails once — commit the tightened file, exactly as you
would commit a reformat.

The allowances that remain are the debt recorded in
[issue #86](https://github.com/antonioterpin/flowgames/issues/86). They
only ever go down.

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

## Periodic deep review

Mirror violations, duplicated fixtures, tests that assert what a mock was
told to return — no gate recognises these; they need a reader. Twice a year,
or after a burst of test-writing, re-run the audit that produced issues
[#76–#88](https://github.com/antonioterpin/flowgames/issues/89): read the
test folders next to the implementations they cover and ask what does not
look professional. File what it finds as issues rather than fixing it in
place, so each class of finding can be fixed and closed on its own.

For a single pull request, `/code-review ultra` covers the same ground on
the diff.
