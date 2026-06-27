"""Every ported experiment module imports cleanly.

A breadth-first guard against API drift: the experiments were ported from a
different branch, so a renamed/removed symbol referenced at import or class-
definition time would break a launcher only when it is run. Importing every
module surfaces that immediately. (Runtime wiring -- e.g. AgentsConfig.make
signatures called inside functions -- is covered by the per-experiment tests.)
"""

from __future__ import annotations

import importlib
import pkgutil

import pytest

import experiments


def _all_modules() -> list[str]:
    """Discover every importable module under the experiments package.

    Returns:
        Sorted, de-duplicated dotted names of all submodules, including any
        that raise on import (captured via the walk error handler).
    """
    names: list[str] = []

    def _onerror(name: str) -> None:
        """Record a module that failed to import during the walk.

        Args:
            name: Dotted name of the module that raised on import.
        """
        names.append(name)

    for info in pkgutil.walk_packages(
        experiments.__path__, experiments.__name__ + ".", onerror=_onerror
    ):
        names.append(info.name)
    return sorted(set(names))


@pytest.mark.parametrize("module_name", _all_modules())
def test_experiment_module_imports(module_name: str) -> None:
    """Importing the module raises nothing.

    Args:
        module_name: Dotted name of the experiments submodule to import.
    """
    importlib.import_module(module_name)
