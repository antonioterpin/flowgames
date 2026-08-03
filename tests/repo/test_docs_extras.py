"""Guard against documentation referencing undefined ``--extra`` names.

Docs drift when an optional-dependency extra is renamed or removed but a
``uv sync --extra <name>`` snippet in the docs keeps the old name. Such a
command fails at provisioning time with
``error: Extra `<name>` is not defined``. This test fails fast instead, in
CI, by checking every ``--extra <name>`` token in the docs against the
extras actually declared in ``pyproject.toml``.
"""

from __future__ import annotations

import re
from pathlib import Path

import tomllib

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXTRA_RE = re.compile(r"--extra[=\s]+([A-Za-z0-9._-]+)")


def _defined_extras() -> set[str]:
    """Return the extras declared under ``[project.optional-dependencies]``."""
    with (_REPO_ROOT / "pyproject.toml").open("rb") as fh:
        pyproject = tomllib.load(fh)
    return set(pyproject["project"]["optional-dependencies"])


def _doc_files() -> list[Path]:
    """Return every Markdown doc plus the top-level README."""
    files = sorted((_REPO_ROOT / "docs").rglob("*.md"))
    readme = _REPO_ROOT / "README.md"
    if readme.exists():
        files.append(readme)
    return files


def _extra_references() -> list[tuple[Path, str]]:
    """Return (file, extra-name) for every ``--extra`` token in the docs."""
    refs: list[tuple[Path, str]] = []
    for path in _doc_files():
        text = path.read_text(encoding="utf-8")
        for match in _EXTRA_RE.finditer(text):
            refs.append((path, match.group(1)))
    return refs


def test_doc_extra_references_are_defined() -> None:
    """Every ``--extra <name>`` in the docs is a real pyproject extra."""
    defined = _defined_extras()
    unknown = [
        f"{path.relative_to(_REPO_ROOT)}: --extra {name}"
        for path, name in _extra_references()
        if name not in defined
    ]
    assert not unknown, (
        "Docs reference undefined extras (fix the doc or the extra name; "
        f"defined extras: {sorted(defined)}):\n  " + "\n  ".join(unknown)
    )


def test_some_extra_reference_exists() -> None:
    """Sanity check: the scan actually finds ``--extra`` usage in the docs."""
    assert _extra_references(), (
        "No --extra references found in docs/ or README.md. Either _EXTRA_RE "
        "or the doc scan broke (which would make "
        "test_doc_extra_references_are_defined pass vacuously), or the docs "
        "genuinely dropped all '--extra' snippets -- update this guard if so."
    )
