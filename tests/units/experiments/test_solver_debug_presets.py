"""Both open-loop setups ship a drop-in ``solver=grid_debug`` fast sweep.

A dense ``solver=grid`` run costs one subprocess trial per grid point, so
validating a wiring change (CAN bus, torque sensor, W&B, the reward
plumbing) against it is slow. Each setup therefore ships a
``configs/solver/grid_debug.yaml``: the same grid solver over a handful of
points, selectable with a single ``solver=grid_debug`` override.

"Drop-in" is the contract under test. A debug preset that sweeps a dotted
path the setup's *default* team preset does not define, or that names an
objective team that preset does not contain, only fails once the run
reaches the solver -- and a preset whose grid is not meaningfully smaller
than the dense one defeats its own purpose. These tests pin all three
against every shipped setup, so a debug preset stays runnable with no
extra overrides.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable
from typing import Any

import pytest
from omegaconf import OmegaConf

from experiments.open_loop_optimization.setup_v0 import build_config as v0
from experiments.open_loop_optimization.setup_v0.configs.agents import (
    team_agent_id as v0_team_agent_id,
)
from experiments.open_loop_optimization.setup_v1 import base_configs as v1
from experiments.open_loop_optimization.setup_v1.base_configs import (
    team_agent_id as v1_team_agent_id,
)

# Each setup ships its Hydra config groups next to its config factory module.
_SETUPS: tuple[tuple[str, pathlib.Path, Callable[[str], str]], ...] = (
    (
        "setup_v0",
        pathlib.Path(v0.__file__).parent / "configs",
        v0_team_agent_id,
    ),
    (
        "setup_v1",
        pathlib.Path(v1.__file__).parent / "configs",
        v1_team_agent_id,
    ),
)
_IDS = [name for name, _, _ in _SETUPS]

# A debug sweep is meant to be eyeballed end to end in one sitting; past a
# handful of points it is a dense sweep with fewer values.
_MAX_DEBUG_TRIALS = 4


def _load(path: pathlib.Path) -> dict[Any, Any]:
    """Load a config file as a plain mapping, interpolations left alone.

    ``config.yaml`` interpolates Hydra-provided values (``${now:...}``,
    ``${hydra.job.name}``) that only exist inside a composed run, and the
    keys read here are literals, so nothing is resolved.

    Args:
        path: Path to the YAML file to load.

    Returns:
        The file's contents as a nested dictionary.
    """
    loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    assert isinstance(loaded, dict), f"{path.name}: expected a mapping"
    return loaded


def _default_teams_preset(configs_dir: pathlib.Path) -> pathlib.Path:
    """Return the ``teams/*.yaml`` preset a bare run of the setup composes.

    Args:
        configs_dir: The setup's ``configs/`` directory.

    Returns:
        Path to the preset named by the ``teams`` entry of the setup's
        ``config.yaml`` defaults list.
    """
    defaults = _load(configs_dir / "config.yaml")["defaults"]
    names = [
        entry["teams"]
        for entry in defaults
        if isinstance(entry, dict) and "teams" in entry
    ]
    assert len(names) == 1, (
        f"{configs_dir}: config.yaml must name exactly one default teams "
        f"preset for a bare run to compose, found {names}"
    )
    return configs_dir / "teams" / f"{names[0]}.yaml"


def _grid_size(params: dict[str, list[Any]]) -> int:
    """Return the number of trials a grid over ``params`` enumerates.

    Args:
        params: Mapping from dotted path to the list of values swept.

    Returns:
        The size of the Cartesian product of the value lists.
    """
    return math.prod(len(values) for values in params.values())


@pytest.mark.parametrize(
    "configs_dir",
    [configs_dir for _, configs_dir, _ in _SETUPS],
    ids=_IDS,
)
def test_setup_ships_a_debug_grid_preset(configs_dir: pathlib.Path) -> None:
    """Every setup offers a fast sweep behind ``solver=grid_debug``."""
    preset = configs_dir / "solver" / "grid_debug.yaml"
    assert preset.is_file(), (
        f"{configs_dir.parent.name}: no solver/grid_debug.yaml, so a short "
        "validation run has to override the full grid by hand"
    )


@pytest.mark.parametrize(
    "configs_dir",
    [configs_dir for _, configs_dir, _ in _SETUPS],
    ids=_IDS,
)
def test_debug_grid_dispatches_to_the_grid_solver(
    configs_dir: pathlib.Path,
) -> None:
    """The debug preset is the grid solver, not a solver of its own."""
    debug = _load(configs_dir / "solver" / "grid_debug.yaml")
    assert debug.get("name") == "grid", (
        f"{configs_dir.parent.name}: grid_debug must select the registered "
        "'grid' solver; any other name fails dispatch in run.py"
    )


@pytest.mark.parametrize(
    ("configs_dir", "agent_id"),
    [(configs_dir, agent_id) for _, configs_dir, agent_id in _SETUPS],
    ids=_IDS,
)
def test_debug_grid_runs_against_the_default_team_preset(
    configs_dir: pathlib.Path, agent_id: Callable[[str], str]
) -> None:
    """Its swept paths and objective team exist in the default preset.

    ``solver=grid_debug`` alone leaves the ``teams`` group at the setup's
    default, so every swept dotted path must resolve there and the
    objective team must be one of that preset's teams. Otherwise the run
    dies mid-sweep on an unknown key or reports no objective at all.
    """
    debug = _load(configs_dir / "solver" / "grid_debug.yaml")
    teams_cfg = OmegaConf.load(_default_teams_preset(configs_dir))

    for path in debug["params"]:
        assert OmegaConf.select(teams_cfg, path) is not None, (
            f"{configs_dir.parent.name}: grid_debug sweeps '{path}', which "
            "the default teams preset does not define, so a bare "
            "'solver=grid_debug' run cannot apply it"
        )

    team_ids = {agent_id(name) for name in OmegaConf.select(teams_cfg, "teams")}
    assert debug["objective_team"] in team_ids, (
        f"{configs_dir.parent.name}: grid_debug scores "
        f"'{debug['objective_team']}', absent from the default teams preset "
        f"{sorted(team_ids)}, so the sweep would report no objective"
    )


@pytest.mark.parametrize(
    "configs_dir",
    [configs_dir for _, configs_dir, _ in _SETUPS],
    ids=_IDS,
)
def test_debug_grid_is_shorter_than_the_dense_grid(
    configs_dir: pathlib.Path,
) -> None:
    """It enumerates a handful of trials, well short of the dense sweep."""
    debug_size = _grid_size(
        _load(configs_dir / "solver" / "grid_debug.yaml")["params"]
    )
    dense_size = _grid_size(
        _load(configs_dir / "solver" / "grid.yaml")["params"]
    )

    assert debug_size <= _MAX_DEBUG_TRIALS, (
        f"{configs_dir.parent.name}: grid_debug enumerates {debug_size} "
        f"trials; a debug sweep is meant to finish within "
        f"{_MAX_DEBUG_TRIALS} subprocess trials"
    )
    assert debug_size < dense_size, (
        f"{configs_dir.parent.name}: grid_debug ({debug_size} trials) saves "
        f"nothing over grid ({dense_size} trials)"
    )


@pytest.mark.parametrize(
    "configs_dir",
    [configs_dir for _, configs_dir, _ in _SETUPS],
    ids=_IDS,
)
def test_debug_grid_values_come_from_the_dense_grid(
    configs_dir: pathlib.Path,
) -> None:
    """Every debug value is a dense-grid value, so results are comparable."""
    debug = _load(configs_dir / "solver" / "grid_debug.yaml")["params"]
    dense = _load(configs_dir / "solver" / "grid.yaml")["params"]

    for path, values in debug.items():
        assert path in dense, (
            f"{configs_dir.parent.name}: grid_debug sweeps '{path}', which "
            "grid does not, so a debug point is not a point of the dense sweep"
        )
        assert set(values) <= set(dense[path]), (
            f"{configs_dir.parent.name}: grid_debug values for '{path}' are "
            f"not a subset of the dense grid's {dense[path]}, so a debug run "
            "cannot be compared against the full sweep"
        )
