"""Guard against backend branching outside component code.

The backend split lives in one place: a component's factory or launcher in
``src/flowgames`` consults ``RUN_ON_HARDWARE`` once, at load time, to pick
which backend consumes the config. Experiment code composes configs and
never branches on the backend -- a node config carries the hardware fields
and the ``sim_config`` adjunct side by side, and overrides are edits to
config values. See ``docs/standards/sim-hw-configs.md``.

This guard flags any ``RUN_ON_HARDWARE`` reference under ``src/experiments``
so a new branch fails here instead of surviving review. Files that predate
the rule are allowlisted until their scheduled refactor lands; the list only
shrinks.
"""

from __future__ import annotations

from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_EXPERIMENTS_ROOT = _REPO_ROOT / "src" / "experiments"

# Pre-rule files awaiting the dedicated refactor (open-loop protocol
# branches and the sim-channel helpers). Do not add entries.
_PENDING_REFACTOR: frozenset[str] = frozenset(
    {
        "open_loop_optimization/setup_v0/build_config.py",
        "open_loop_optimization/setup_v1/base_configs.py",
        "shared/sim_channel.py",
    }
)


def test_experiments_never_branch_on_the_backend() -> None:
    """No experiment file references ``RUN_ON_HARDWARE``."""
    offenders = sorted(
        str(path.relative_to(_EXPERIMENTS_ROOT))
        for path in _EXPERIMENTS_ROOT.rglob("*.py")
        if "RUN_ON_HARDWARE" in path.read_text(encoding="utf-8")
        and str(path.relative_to(_EXPERIMENTS_ROOT)) not in _PENDING_REFACTOR
    )

    assert offenders == [], (
        "Experiment code must not branch on the backend; put both variants "
        "in the component's config and let its factory pick at load "
        "(docs/standards/sim-hw-configs.md). Offending files: "
        f"{offenders}"
    )


def test_the_pending_refactor_allowlist_only_shrinks() -> None:
    """Every allowlisted file still exists and still needs the exemption."""
    for entry in sorted(_PENDING_REFACTOR):
        path = _EXPERIMENTS_ROOT / entry
        assert path.is_file(), (
            f"{entry} is allowlisted but gone; remove the entry so the "
            "allowlist only shrinks"
        )
        assert "RUN_ON_HARDWARE" in path.read_text(encoding="utf-8"), (
            f"{entry} no longer references RUN_ON_HARDWARE; remove the "
            "entry so the allowlist only shrinks"
        )
