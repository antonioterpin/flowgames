# GitHub Copilot Instructions for FlowGames

This file configures GitHub Copilot for development within the FlowGames project.

## Quick Start

All project guidelines are documented in the `docs/` folder. Refer to:

- **Standards & Practices**: See `docs/standards/` for coding style, type hints, docstrings, and testing conventions
- **Workflows**: See `docs/workflows/` for step-by-step procedures:
  - `docs/workflows/feature.md` — Implementing new features
  - `docs/workflows/bugfix.md` — Fixing bugs
  - `docs/workflows/refactor.md` — Refactoring code
  - `docs/workflows/api-validation.md` — API validation
  - `docs/workflows/docs.md` — Documentation updates
- **Architecture**: See `docs/guides/architecture/` for code structure and design patterns

## Essential Rules

1. **Always use `uv run`** for commands (never assume global installs)
2. **Run quality gates before finishing**: pre-commit hooks must pass
3. **Write tests first** (TDD approach)
4. **Use Google-style docstrings** with types in signatures only
5. **Prefer JAX** for ML/numerical code
6. **Never push to remote** — commits are pushed centrally

## Key Project Details

- **Language**: Python 3.11+
- **Framework**: JAX/Flax
- **Package Manager**: `uv`
- **Documentation Root**: `docs/`

For complete details, see `docs/index.md`.
