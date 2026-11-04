# Code quality gates

All modified code must pass the following quality gates before a task is considered complete.

---

## Required checks

- **Ruff and Black must pass** on all modified files.
- **BasedPyright must pass** (standard mode).

## Running quality gates

Before finishing a task, **run both**:
```bash
uv run pre-commit run --all-files
uv run pre-commit run --hook-stage push --all-files
```

**A task is NOT complete unless these checks pass.**

---

Python linting and formatting settings live in `pyproject.toml`; `.pre-commit-config.yaml` also configures Prettier for JavaScript, CSS, and HTML. Do not override rule selection via CLI flags in pre-commit or scripts. Pre-commit controls *when* tools run, not *what* rules apply.
