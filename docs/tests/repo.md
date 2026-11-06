# Repository guards

`tests/repo/` holds tests that check the repository itself -- packaging
metadata, docs, and scripts staying consistent with each other -- rather
than any `flowgames` module. They mirror no source package, which is why
they sit outside [`tests/units/`](units/index.md).

| File | What it tests |
|---|---|
| `test_worker_environment.py` | Parallel workers and separate test runs use independent logging sockets and PID registries; serial settings stay intact and long socket overrides still produce bindable paths. |
| `test_kvaser_installer.py` | Kvaser installer upgrades with isolated system commands: stale module collisions, backup retention, fresh installs and reruns, busy drivers, failed installs, and installed/loaded build verification |
| `test_docs_extras.py` | Every `--extra <name>` token in the docs names an extra actually declared in `pyproject.toml` (fails here instead of at provisioning time) |
| `test_docs_test_tree.py` | [`docs/tests/`](index.md) and the test tree still describe each other: every `.py` path the pages name exists, every test file has a row, and every test package `__init__.py` says what its folder covers |
| `test_console_handler_guard.py` | Logging scanner: shared console ownership, scoped CLI/recovery print exceptions, and hook failure reporting |
| `test_comment_hygiene_guard.py` | The pre-commit scanner `scripts/check_comment_hygiene.py`: misaligned continuation comments and over-wide comments are flagged in both Python and markdown fences, while tool directives, unbreakable URLs, standalone comments and over-long *code* lines are not |
| `test_assert_message_guard.py` | The pre-commit scanner `scripts/check_assert_messages.py`: a message-free assert is reported with its line in both `src/` and `tests/`, a described one is not, paths outside those roots (where the `third_party/` submodule lives) are skipped, and the repository itself is clean |
| `test_ruff_config.py` | Ruff remains a pre-commit gate, while rule selection and other lint settings come only from `pyproject.toml` instead of hook arguments that silently override it |
| `test_backend_branch_guard.py` | Experiment code never branches on the backend: any `RUN_ON_HARDWARE` reference under `src/experiments` fails here, outside a shrinking allowlist of files awaiting their scheduled refactor (the rule lives in `docs/standards/sim-hw-configs.md`) |
| `test_lint_conventions_guard.py` | The pre-commit scanner `scripts/check_lint_conventions.py`: module-global rebinding is flagged in the tuple-unpacked form Ruff's `PLW0603` misses, a statically-known symbol resolved through `importlib` is flagged while a computed module path or attribute is not, a `# noqa` that states no reason is flagged while one motivated inline or on the line above is not, and the repository itself is clean |
| `test_patch_coverage_gate.py` | The pre-push gate `scripts/check_patch_coverage.py`: `pyproject.toml` keeps measuring both `flowgames` and `experiments`, the diff-cover invocation excludes the ungated `src/experiments` patterns, and those patterns span nested experiments files without touching `src/flowgames` |

The scanner and gate guards check `scripts/`, not a `flowgames` module, so
they belong here rather than under `tests/units/`. Keeping them out of
`tests/units/` also keeps them out of the mutation run, which works on a
copy of the tree where a repository check can only be wrong.

A page may name a test file that a pull request is still adding -- the
docs-first workflow puts the row in before the file. List such paths in
`_FORWARD_REFERENCES` in `test_docs_test_tree.py` and drop the entry when
the file lands.
