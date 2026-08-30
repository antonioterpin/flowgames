"""Locate the DreamerV3 fork checked out as a git submodule.

The fork lives under ``third_party/dreamerv3`` and ships two top-level
packages, ``dreamerv3`` and ``embodied``, that upstream imports by putting
the repository root on ``sys.path``. This module does the same, once, from
the one place every Dreamer import in FlowGames goes through.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[5]
DREAMERV3_ROOT: Path = REPO_ROOT / "third_party" / "dreamerv3"

# Files whose presence shows the submodule is checked out rather than the
# empty mount point a clone without ``--recurse-submodules`` leaves behind.
_REQUIRED: tuple[str, ...] = ("dreamerv3/configs.yaml", "embodied/__init__.py")


def ensure_importable(root: Path = DREAMERV3_ROOT) -> Path:
    """Put the DreamerV3 fork on ``sys.path`` and return its root.

    Args:
        root: Checkout of the fork; the submodule path by default.

    Returns:
        The fork's root directory.

    Raises:
        RuntimeError: If the submodule is not checked out.
    """
    missing = [rel for rel in _REQUIRED if not (root / rel).is_file()]
    if missing:
        raise RuntimeError(
            f"The DreamerV3 submodule is not checked out at {root} "
            f"(missing {missing}). Run `git submodule update --init` "
            f"from {REPO_ROOT}."
        )
    # Appended, not prepended: the fork's root also holds top-level
    # ``plot.py`` / ``setup.py`` that must not shadow first-party modules.
    # (``dreamerv3.main`` prepends its own root when imported; that is the
    # fork's behavior, mirrored from upstream.)
    if str(root) not in sys.path:
        sys.path.append(str(root))
    return root
