# Linting & formatting policy

## Configuration

- **All linting and formatting rules live in `pyproject.toml`.**
  - Do not override rule selection via CLI flags in pre-commit or scripts.
  - Pre-commit controls *when* tools run, not *what* rules apply.

## Ruff as single source of truth

- **Ruff is the single source of truth** for:
  - unused variables/imports
  - import ordering
  - modern typing syntax
  - docstring style
  - low-noise bug patterns

## Conventions Ruff cannot report

Three rules this repository relies on fall outside what Ruff reports, so the
`lint-conventions` pre-commit hook
([`scripts/check_lint_conventions.py`](../../scripts/check_lint_conventions.py))
enforces them. Run it over the whole repository with:

```bash
uv run python scripts/check_lint_conventions.py
```

- **Components hold their loggers per instance.** `set_loggers` assigns
  `self._summary_logger` and `self._episodic_logger`; module-level
  `summary_logger` / `episodic_logger` are rebound from every instance and
  outlive all of them. Ruff's `PLW0603` reports `global x` followed by
  `x = ...`, but not `global a, b` followed by `a, b = f()` — the form every
  component logger uses — so it reports none of them. The modules still
  awaiting conversion are listed in `GLOBAL_REBIND_ALLOWLIST` and that list
  may only shrink (issue #152).
- **Statically-known symbols are imported, not resolved through `importlib`**
  (see [Import organization](#import-organization)).
- **Every `# noqa` says why**, after the rule codes on the same line or in a
  comment directly above it. The directive records that a rule does not fit;
  without the reason the next reader cannot tell an accepted constraint from
  an unfixed problem. Prefer removing the suppression by fixing the code; when
  a whole file cannot satisfy a rule — a fake mirroring a vendor SDK's
  camelCase, say — put it in `[tool.ruff.lint.per-file-ignores]` with its
  reason instead of repeating the directive.

---

## Allowed exceptions

- Allowed uppercase local variable names for tensor dimensions:
  - `H`, `W`, `B`, `N`, `T`

---

## Import organization

- **Imports must be at the top of the file** by default.
  - Local imports (inside functions/methods) are allowed **only** to avoid circular dependencies or for specific performance/lazy-loading reasons.
  - If a local import is used, it **must** be documented with a comment above it explaining why it's not at the top-level.
- **A deferred import is still written as an import**, carrying
  `# noqa: PLC0415` and the comment above it that states the constraint.
  Naming one symbol of one module through `importlib` instead — `getattr(
  importlib.import_module("a.b"), "C")` or `importlib.import_module("a.b").C` —
  resolves what `from a.b import C` resolves while typing it as `Any` and
  hiding the deferral from the linter.
  - `importlib` stays for a lookup that is genuinely dynamic, where the module
    path or the attribute is computed, and for binding a module to a name so
    a test can intercept the load (see `_load_canlib_backend`).

### Never guard imports with try/except

Wrap an import in a `try/except` block **only when explicitly instructed** to do so.

**Rationale:** Guarded imports hide missing dependencies until the code path that uses the symbol is executed, turning a clear `ModuleNotFoundError` at startup into a cryptic `AttributeError` deep inside a call stack. If a dependency is optional, the optionality must be expressed in the project's packaging (e.g. an extras group in `pyproject.toml`), not silenced in source.

```python
# Wrong
try:
    from canlib import canlib
except (ImportError, OSError):
    canlib = None  # type: ignore[assignment]

# Right
from canlib import canlib
```
