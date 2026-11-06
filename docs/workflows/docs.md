---
description: Documentation-only change
---

# Documentation workflow

Use when updating docstrings, README/docs, or comments.

## Standards
- Adhere to **Docstring & Typing** rules in [`typing-docstrings.md`](../standards/typing-docstrings.md).
- Follow **Markdown heading capitalization** in [`code-clarity.md`](../standards/code-clarity.md): use sentence case (capitalize only the first word, except proper nouns/acronyms).
- Follow **Markdown link path rules** in [`code-clarity.md`](../standards/code-clarity.md): use relative links for repository-internal targets.
- Keep configuration values in their executable source files. Link to presets,
  schemas and builders instead of copying YAML, configuration dictionaries or
  tables of current defaults into prose. Explain keys, units, choices and
  behavior. For Hydra runs, show `--cfg job --resolve` with the intended
  overrides; machine-local overlays still need to be checked separately.
  Command examples may demonstrate explicit inputs, but must not present them
  as the shipped defaults. Use operator-supplied variables for device addresses,
  paths and experiment tuning.

1. Make doc changes (focus on "why" and "how to use").
// turbo
2. Run formatting/lint gate if Python files were touched:
   ```bash
   uv run pre-commit run --all-files
   ```
3. If docs describe behavior that is testable, ensure tests exist or add them.

**Done criteria:**
- Docs are consistent with code
- Markdown headings use sentence-case capitalization
- Repository-internal links are relative and resolve correctly
- Any touched code still passes `pre-commit`
