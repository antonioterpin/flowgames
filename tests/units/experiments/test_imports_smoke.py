"""Every ported experiment module imports cleanly.

A breadth-first guard against API drift: the experiments were ported from a
different branch, so a renamed/removed symbol referenced at import or class-
definition time would break a launcher only when it is run. Importing every
module surfaces that immediately. (Runtime wiring -- e.g. AgentsConfig.make
signatures called inside functions -- is covered by the per-experiment tests.)

Two subtrees get special handling so this stays green under CI, which installs
``uv sync --extra dev`` only (no ``stable-baselines3`` extra):

- The **vendored DreamerV3 / embodied** tree is pruned from the walk. Its
  package ``__init__`` eagerly imports ``dreamerv3.main``, whose import side
  effects (``sys.path.insert``, a global log-handler attach, and jax init)
  must not run at collection -- and under ``filterwarnings = ["error"]`` a
  leaked ``ResourceWarning`` could fail an unrelated test. Pruning happens
  *before* descent: ``pkgutil`` imports a package to recurse into it, so
  merely filtering the results is not enough.
- Modules importing a distribution that ships only in an **optional extra**
  (``stable-baselines3``) are turned into a ``skip`` naming the extra, rather
  than a hard failure, when that extra is absent.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterable

import pytest

import experiments

# Vendored DreamerV3 / embodied subtree. Its ``__init__`` eagerly imports the
# vendored ``dreamerv3.main`` (sys.path.insert, global log-handler attach, jax
# init), so the package cannot be imported without those side effects -- we
# prune the whole subtree from the walk before ever importing it.
_VENDORED_ROOT: str = "experiments.drag_control.common.agents.dreamer"

# Distribution -> optional extra that ships it. When the extra is absent,
# importing a module that needs it raises ``ModuleNotFoundError`` and we skip.
# ``elements`` / ``portal`` / ``gym`` / ``gymnasium`` are *core* dependencies
# (verified against pyproject), so failing to import them is a real error.
_OPTIONAL_EXTRA_BY_DISTRIBUTION: dict[str, str] = {
    "stable_baselines3": "stable-baselines3",
    "torch": "stable-baselines3",
}


def _is_vendored(name: str) -> bool:
    """Return whether a dotted module name is in the vendored dreamer subtree.

    Args:
        name: Dotted module name to test.

    Returns:
        True if ``name`` is the vendored root or one of its descendants.
    """
    return name == _VENDORED_ROOT or name.startswith(_VENDORED_ROOT + ".")


def _collect_modules(
    path: Iterable[str], prefix: str, names: list[str]
) -> None:
    """Recursively record importable module names, pruning the vendored tree.

    Packages are imported to enumerate their submodules; the vendored subtree
    is skipped *before* that import so its side effects never run at
    collection. A package that cannot be imported (e.g. it needs an optional
    extra) is still recorded -- the parametrized test imports it and skips or
    fails as appropriate -- but its submodules are not enumerated.

    Args:
        path: Package search path to iterate (a package ``__path__``).
        prefix: Dotted-name prefix for modules found on ``path``.
        names: Accumulator that collects the discovered dotted names.
    """
    for info in pkgutil.iter_modules(path, prefix):
        name = info.name
        if _is_vendored(name):
            continue
        names.append(name)
        if info.ispkg:
            try:
                module = importlib.import_module(name)
            except Exception:
                continue
            _collect_modules(module.__path__, name + ".", names)


def _all_modules() -> list[str]:
    """Discover every importable module under the experiments package.

    Returns:
        Sorted, de-duplicated dotted names of all submodules, excluding the
        vendored DreamerV3 / embodied subtree.
    """
    names: list[str] = []
    _collect_modules(experiments.__path__, experiments.__name__ + ".", names)
    return sorted(set(names))


@pytest.mark.parametrize("module_name", _all_modules())
def test_experiment_module_imports(module_name: str) -> None:
    """Importing the module raises nothing (or skips on a missing extra).

    Args:
        module_name: Dotted name of the experiments submodule to import.
    """
    try:
        importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        distribution = (exc.name or "").split(".")[0]
        extra = _OPTIONAL_EXTRA_BY_DISTRIBUTION.get(distribution)
        if extra is None:
            raise
        pytest.skip(
            f"module '{module_name}' requires the optional '{extra}' extra "
            f"(missing distribution '{distribution}'); install with "
            f"`uv sync --extra dev --extra {extra}`"
        )
