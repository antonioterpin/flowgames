"""Keep pre-commit's Ruff hooks aligned with ``pyproject.toml``.

Ruff CLI settings override the repository configuration.  Passing them from
pre-commit can therefore make local and CI linting enforce only a subset of
the rules declared in ``pyproject.toml``.  These tests keep rule selection and
other lint settings in their documented single source of truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

_REPO_ROOT = Path(__file__).resolve().parents[2]
_PRE_COMMIT_CONFIG = _REPO_ROOT / ".pre-commit-config.yaml"
_RUFF_REPOSITORY = "https://github.com/astral-sh/ruff-pre-commit"
_SETTING_FLAGS = {
    "--config",
    "--extend-fixable",
    "--extend-ignore",
    "--extend-select",
    "--extend-unfixable",
    "--fixable",
    "--ignore",
    "--line-length",
    "--preview",
    "--select",
    "--target-version",
    "--unfixable",
}


def _ruff_hook_arguments() -> dict[str, list[str]]:
    """Return each configured Ruff hook's command-line arguments."""
    config: dict[str, Any] = YAML(typ="safe").load(
        _PRE_COMMIT_CONFIG.read_text(encoding="utf-8")
    )
    hooks: dict[str, list[str]] = {}
    for repository in config["repos"]:
        if repository["repo"] != _RUFF_REPOSITORY:
            continue
        for hook in repository["hooks"]:
            name = hook.get("name", hook["id"])
            hooks[name] = hook.get("args", [])
    return hooks


def test_ruff_hooks_defer_settings_to_pyproject() -> None:
    """No Ruff hook may override lint settings at the command line."""
    violations = [
        f"{hook}: {argument}"
        for hook, arguments in _ruff_hook_arguments().items()
        for argument in arguments
        if argument.split("=", maxsplit=1)[0] in _SETTING_FLAGS
    ]

    assert not violations, (
        "Ruff settings belong in pyproject.toml, but pre-commit overrides:\n  "
        + "\n  ".join(violations)
    )


def test_at_least_one_ruff_hook_is_configured() -> None:
    """The settings guard must not pass vacuously after Ruff is removed."""
    assert (
        _ruff_hook_arguments()
    ), "No Ruff hook is configured; linting must remain a pre-commit gate."
