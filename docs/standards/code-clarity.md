# Comments & code clarity

## Comment philosophy

- **Do not pollute the code with comments explaining reasoning step-by-step.**
- This applies to inline comments; docstrings are an exception.
- Comments should explain **why** something is done, not:
  - what the code does (the code should be readable)
  - how it does it (that should be clear from implementation)

## Good comment example

```python
# Keep gradient magnitudes comparable across resolutions to prevent training
# instability.
```

---

## Comment width and wrapping

A comment must not push its line past the limit that
`[tool.ruff] line-length` sets in `pyproject.toml`, and a comment that wraps
continues at the column of the `#` it continues:

```python
    "max_actuation_speed": 0.30,            # unnormalized max speed command
                                            # (default 0.25)
```

This holds inside markdown code fences too. ruff cannot see there, so
annotated config examples are where the rule drifts: they had reached 130
columns, and every continuation comment in the launcher docs sat one column
right of its anchor because each new one matched its neighbours.

Two things are exempt, because wrapping them would break working code:

- **Tool directives** -- `# type: ignore[...]`, `# noqa: ...`,
  `# pyright: ignore[...]`, `# pragma: no cover`. These bind to the line they
  sit on and silence nothing once moved off it.
- **Comments holding an unbreakable token** longer than the space available,
  typically a URL.

When a block's comment column is so deep that wrapping would double its
height, move the annotation above the line instead, or shorten it:

```python
    # output topic for seeding density
    "seeding_density_topic": "vision.seeding_density",
```

The `comment-hygiene` pre-commit hook
([`scripts/check_comment_hygiene.py`](../../scripts/check_comment_hygiene.py))
enforces both rules. Run it over the whole repository with:

```bash
uv run python scripts/check_comment_hygiene.py
```

---

## Assertion messages

- **Every `assert` carries a message**, in library code as well as in tests.
  The `assert-messages` pre-commit hook enforces it; only third-party
  code under `third_party/` (the DreamerV3 submodule) is exempt.
- In library code the assert is a runtime precondition, and its traceback
  shows the expression and nothing else. The message carries the invariant
  the expression was protecting, and where it was relied on:
  - ✅ `assert state is not None, "dashboard state is None in api_state"`
  - ❌ `assert state is not None`
- In tests the message says which contract broke, not which values
  differed -- pytest already prints the values. See
  [the testing standard](testing.md).

---

## American English

- All prose in this repository uses **American English** spelling.
- This rule applies to code (comments, docstrings, identifiers, log/error messages) and markdown documentation.
- Prefer `-ize` / `-ization` over `-ise` / `-isation` (`optimize`, `normalize`, `serialize`).
- Prefer `-or` over `-our` (`color`, `behavior`, `favor`).
- Prefer `-er` over `-re` (`center`, `meter`).
- Examples:
  - ✅ `normalize`, `optimization`, `behavior`, `serialized`, `center`
  - ❌ `normalise`, `optimisation`, `behaviour`, `serialised`, `centre`

---

## Avoid unnecessary special characters

- Prefer characters that are easily available on a US keyboard. Do not reach for fancy Unicode glyphs when a plain equivalent exists.
- Standard punctuation (`"`, `'`, etc.) is fine, and **emojis are allowed** (e.g. ✅/❌ as pedagogical markers, ✓/✗ in CLI output).
- **Do not use raw Unicode math/Greek/unit symbols** (`π`, `σ`, `µ`, `±`, `≈`, `≤`, etc.) from the keyboard, even in docstrings. For math, use **LaTeX with ReadTheDocs convention** instead--it renders properly in the docs:
  - In docstrings (Sphinx/reST): ``:math:`\mu\mathrm{s}` ``, ``:math:`2\pi f t` ``, ``:math:`\pm 1` ``.
  - In markdown (MyST/ReadTheDocs): `$\mu\mathrm{s}$`, `$2\pi f t$`, `$\pm 1$`.
  - In runtime-facing strings (logs, prints, CLI output) where LaTeX will not render: use plain ASCII (`us`, `2*pi*f*t`, `+/-`).
- Do not write half-measures like `\mus` outside a math environment--wrap LaTeX in the proper role/delimiters, or fall back to plain ASCII.
- This rule applies to all code, comments, docstrings, log/error messages, and markdown documentation.
- Examples of substitutions to make:
  - Use `...` instead of the single ellipsis character.
  - Use `"` and `'` instead of curly/smart quotes.
  - Use `-` or `--` instead of en/em dashes.
  - Use `->` instead of arrow glyphs.

---

## Header and title capitalization

- In markdown documentation **and in docstrings**, **only capitalize the first word** of headers, titles, and docstring section headings.
- This rule applies to all Markdown files in the repository (including `docs/`, `README.md`, experiment `*.md` files, PR/issue templates) and to all Python docstrings (including the first-line summary and any in-docstring section headings).
- Keep proper nouns, library names, and acronyms as needed (for example, `GitHub`, `API`, `JAX`, `NumPy`, `Gym`, `Gymnasium`, `PPO`, `FlowGames`).
- Examples:
  - ✅ `## Miss behavior` (not `## Miss Behavior`)
  - ✅ `## Hardware setup` (not `## Hardware Setup`)
  - ✅ `## Logged signals` (not `## Logged Signals`)
  - ✅ `## Type ignore & lint suppressions` (not `## Type Ignore & Lint Suppressions`)
  - ✅ `# Experiment PPO drag control` (keep `PPO` acronym, lowercase the rest)
  - ✅ `"""Finite state machine for the FlowGames environment."""` (not `Finite State Machine`)
---
## Markdown link paths

- For links to files or folders in this repository, use **relative paths**.
- This rule applies to markdown documentation in the repository (for example `docs/`, `README.md`, `CONTRIBUTING.md`).
- Do not use absolute local paths such as `file:///...`, `/home/...`, or `C:\...`.
- Do not use repository-internal raw GitHub links (`https://raw.githubusercontent.com/...`) when the target file exists in this repo; use relative links so IDE navigation works.
- Examples:
  - ✅ `[Code clarity](../standards/code-clarity.md)`
  - ✅ `[Contributing](docs/guides/contributing.md)`
  - ❌ `[Code clarity](file:///home/user/project/docs/standards/code-clarity.md)`
  - ❌ `[Contributing](https://raw.githubusercontent.com/org/repo/main/CONTRIBUTING.md)`
