The automatic gates catch what a machine can recognise. This checklist
covers what it cannot: defects in how the suite is *written*, which pass
every gate because each one runs green.

Work through it against the current tree. File each finding as its own
issue rather than fixing everything here — one issue per class of finding
keeps each fix reviewable and closable on its own. Close this issue when
the pass is done, whether or not the issues it opened are.

See [`docs/workflows/test-suite-health.md`](../docs/workflows/test-suite-health.md)
for what the automatic gates already cover.

### Assertions that cannot fail

- [ ] Run mutation testing over one subsystem —
      `uv run --with mutmut mutmut run "flowgames.<subsystem>.*"` — and
      triage every survivor into "missing test" or "equivalent mutant".
- [ ] No assertion restates its own setup, checks that a mock returned what
      it was told to return, or verifies the Python runtime rather than
      flowgames.
- [ ] No `try`/`except` swallows an `AssertionError`, and no test asserts
      only that a call returned without raising.

### Structure

- [ ] Every folder under `tests/units/` still mirrors the package it
      covers; `tests/repo/` and `tests/benchmarks/` are the only exceptions.
- [ ] Shared fakes and fixtures live in `tests/support/` or a `conftest.py`
      rather than duplicated across files.
- [ ] Each test file covers one concern, and its module docstring still
      describes what the file actually pins.

### Determinism

- [ ] No test uses `time.sleep` as synchronization, and no assertion
      depends on wall-clock timing outside `tests/benchmarks/`.
- [ ] The opt-in markers (`integration`, `live_hw`, `run_explicitly`,
      `benchmark`) still gate exactly what they claim to.

### Coverage the gates cannot see

- [ ] Modules with no test file at all — patch coverage only ever sees the
      lines a diff touches.
- [ ] Error branches and failure paths, not only the happy path.

### Documentation and tooling

- [ ] The `docs/tests/` rows still describe what each file pins. The
      automatic guard proves the file exists; only a reader can tell
      whether the description is still true.
- [ ] The scanners under `scripts/` still catch what they claim, and their
      guards in `tests/repo/` still fail when the rule is broken.
