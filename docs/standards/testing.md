# Testing policy

## Test framework

- **Always use `pytest`** for testing.

---

## Test structure

- Test directories **mirror `src/flowgames/`** so you can find tests by module path.
- **Each test folder has documentation** explaining what the tests inside cover.
  See [docs/tests/](../tests/index.md) for the full directory structure and organization.
- **Each `__init__.py`** in test folders has a module docstring summarizing
  the folder's scope.
- **Keep test files small and focused.** One file per concern or layer--e.g.,
  `test_myactuator_protocol.py`, `test_myactuator_config.py`,
  `test_myactuator_actuator.py`, `test_myactuator_hardware.py`.
- Each test file has a **module-level docstring** explaining what behavior it verifies.

---

## Test design

- **Functionality-driven tests only.** Test behavior and contracts, not
  implementation details. Drop tests that just verify a constructor sets an
  attribute or that a type check fires.
- Use **multiple small unit tests** rather than one large test.
- Add **integration tests** when behavior spans multiple components.
- Define the inputs needed by a behavior test explicitly. Do not snapshot
  shipped presets or assert their current budgets, rates, motor IDs, model
  sizes or reward tuning. Changing a valid experiment recipe must not require
  changing tests. Generic discovery and parser validation are useful; expected
  outputs should come from the behavior under test, not a duplicate of a preset.

---

## Docs-first workflow

When adding tests to a new area:

1. **Document in [docs/tests/](../tests/index.md)** what will be tested.
2. **Write the test file** with a module docstring explaining the tested behavior.
3. Each test function gets a **one-line docstring** saying what contract it verifies.
4. Implement the tests, run them, iterate.

---

## Testing best practices

- Prefer `pytest.mark.parametrize` over repeated tests.
- **Always check `tests/conftest.py`** for existing fixtures before adding new ones.
- **Always include a message in `assert` statements**, saying which contract
  broke rather than which values differed -- pytest already prints the values.
  `assert fb.shape == (0,), f"Expected (0,), got {fb.shape}"` restates the
  output; `assert fb.shape == (0,), f"An empty command must give empty
  feedback, got {fb.shape}"` says what the test was for.
- Use `pytest.mark.skip(reason=...)` for tests that need adaptation, with a
  clear reason explaining what changed.
- **Narrow every `pytest.raises`** with `match=` (or a more specific
  exception), so the test pins the failure it means and not any other one
  the call could produce.
- Hardware-dependent tests use session-scoped fixtures that call `detect_port()`
  and skip when no device is found.

---

## Automatic guardrails

Several of the rules above are enforced rather than remembered: bare
asserts and unmatched `pytest.raises` fail at commit time, order dependence
and untested new lines fail at push time, and a test file with no
documentation row fails the suite. Mutation testing and a periodic deep
review cover the classes no gate can recognise.

See [the test-suite health workflow](../workflows/test-suite-health.md) for
what each gate catches, how to reproduce a shuffled failure, and how to run
mutation testing on one subsystem.
