# Repository guards

`tests/repo/` holds tests that check the repository itself — packaging
metadata, docs, and scripts staying consistent with each other — rather
than any `flowgames` module. They mirror no source package, which is why
they sit outside [`tests/units/`](units/index.md).

| File | What it tests |
|---|---|
| `test_docs_extras.py` | Every `--extra <name>` token in the docs names an extra actually declared in `pyproject.toml` (fails here instead of at provisioning time) |
