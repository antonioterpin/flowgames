"""Tests for the machine-local config overlay in the diagnostics harness.

The values identifying the tabletop water channel and the machine driving
it (device serials, calibration results, vendor install paths) live in a
git-ignored ``tests/hw_diagnostics/configs/local.yaml``, layered
over the committed configs by ``load_local_config``: the overlay section named
after the config deep-merges over the base file, keys still ``null`` after
the merge are dropped, and a consumer's required keys fail at load time with
an error that names the dotted key and points at ``local.yaml.example`` and
the setup walkthrough. A consistency test pins the fresh-install guarantee:
every ``null`` sentinel in the committed configs has a filled-in counterpart
in ``local.yaml.example``, so the template can never drift.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import goggles as gg
import pytest

from tests.hw_diagnostics import _harness

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIGS_DIR = REPO_ROOT / "tests" / "hw_diagnostics" / "configs"
EXAMPLE_PATH = CONFIGS_DIR / "local.yaml.example"

_OverlayWriter = Callable[[str], None]


def _write_yaml(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


@pytest.fixture
def base_config(tmp_path: Path) -> str:
    """A base config with one scalar, one nested dict, and one list."""
    return _write_yaml(
        tmp_path / "vision.yaml",
        "warmup_iters: 5\n"
        "camera_config:\n"
        "  laser_port: null\n"
        "  laser_freq: 60\n"
        "  homography: null\n"
        "ranges: [1, 2]\n",
    )


@pytest.fixture
def no_local(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the harness at a local.yaml path that does not exist."""
    monkeypatch.setattr(
        _harness, "LOCAL_CONFIG_PATH", str(tmp_path / "absent" / "local.yaml")
    )


@pytest.fixture
def local_overlay(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> _OverlayWriter:
    """Write a local.yaml overlay and point the harness at it."""
    path = tmp_path / "local.yaml"

    def _write(text: str) -> None:
        _write_yaml(path, text)

    monkeypatch.setattr(_harness, "LOCAL_CONFIG_PATH", str(path))
    return _write


def test_deep_merge_overrides_scalar() -> None:
    """An overlay scalar replaces the base value for the same key."""
    merged = _harness.deep_merge({"a": 1, "b": 2}, {"a": 9})
    assert merged == {
        "a": 9,
        "b": 2,
    }, f"Overlay scalar must win and untouched keys must survive: {merged}"


def test_deep_merge_merges_nested_dicts() -> None:
    """Nested dicts merge key by key instead of being replaced whole."""
    merged = _harness.deep_merge(
        {"cam": {"port": None, "freq": 60}}, {"cam": {"port": "/dev/ttyUSB3"}}
    )
    assert merged == {
        "cam": {"port": "/dev/ttyUSB3", "freq": 60}
    }, f"Nested overlay must keep the base's sibling keys: {merged}"


def test_deep_merge_replaces_lists_whole() -> None:
    """Lists are replaced whole, never merged element-wise."""
    merged = _harness.deep_merge({"sensors": [1, 2, 3]}, {"sensors": [9]})
    assert merged == {
        "sensors": [9]
    }, f"An overlay list must replace the base list entirely: {merged}"


def test_deep_merge_does_not_mutate_inputs() -> None:
    """Merging leaves both input mappings unchanged."""
    base = {"cam": {"freq": 60}}
    overlay = {"cam": {"port": "x"}}
    _harness.deep_merge(base, overlay)
    assert base == {"cam": {"freq": 60}}, f"Base was mutated: {base}"
    assert overlay == {"cam": {"port": "x"}}, f"Overlay was mutated: {overlay}"


def test_without_local_file_base_values_pass_through(
    base_config: str, no_local: None
) -> None:
    """With no local.yaml the base config loads unchanged (nulls dropped)."""
    config = _harness.load_local_config("vision", path=base_config)
    assert (
        config["warmup_iters"] == 5
    ), f"Base value must survive a no-overlay load: {config}"
    assert (
        config["camera_config"]["laser_freq"] == 60
    ), f"Nested base value must survive a no-overlay load: {config}"


def test_null_sentinels_load_as_absent_keys(
    base_config: str, no_local: None
) -> None:
    """A null value in the merged config means unset: the key is dropped."""
    config = _harness.load_local_config("vision", path=base_config)
    assert (
        "laser_port" not in config["camera_config"]
    ), f"Null sentinel must be dropped, not passed as None: {config}"


def test_local_overlay_layers_over_explicit_path(
    base_config: str, local_overlay: _OverlayWriter
) -> None:
    """The named overlay section merges over the base, base siblings kept.

    ``base_config`` stands in for a script's explicit ``--config``: the
    overlay applies to it all the same.
    """
    local_overlay(
        "vision:\n  camera_config:\n    laser_port: /dev/ttyUSB3\n"
        "other_section:\n  ignored: true\n"
    )
    config = _harness.load_local_config("vision", path=base_config)
    assert (
        config["camera_config"]["laser_port"] == "/dev/ttyUSB3"
    ), f"Overlay value must be visible after layering: {config}"
    assert (
        config["camera_config"]["laser_freq"] == 60
    ), f"Base keys not named in the overlay must survive: {config}"
    assert (
        "ignored" not in config
    ), f"Other overlay sections must not leak into this config: {config}"


def test_missing_required_key_raises_with_fix_instructions(
    base_config: str, no_local: None
) -> None:
    """An unset required key fails at load time with the full fix pointer.

    The error must name the dotted key and point at local.yaml.example and
    the docs walkthrough.
    """
    with pytest.raises(
        _harness.LocalConfigError,
        match=(
            r"Local value 'vision\.camera_config\.laser_port' for this "
            r"tabletop water channel is not set.*"
            r"tests/hw_diagnostics/configs/local\.yaml\.example.*"
            r"docs/hw_diagnostics/local-config\.md"
        ),
    ):
        _harness.load_local_config(
            "vision",
            path=base_config,
            require=("camera_config.laser_port",),
        )


def test_all_missing_required_keys_are_named_together(
    base_config: str, no_local: None
) -> None:
    """Every missing required key appears in the single error message."""
    with pytest.raises(
        _harness.LocalConfigError,
        match=(
            r"Local values 'vision\.camera_config\.laser_port', "
            r"'vision\.camera_config\.homography' for this tabletop water "
            r"channel are not set"
        ),
    ):
        _harness.load_local_config(
            "vision",
            path=base_config,
            require=(
                "camera_config.laser_port",
                "camera_config.homography",
            ),
        )


def test_required_key_satisfied_by_overlay_does_not_raise(
    base_config: str, local_overlay: _OverlayWriter
) -> None:
    """A required key filled in by local.yaml loads without error."""
    local_overlay("vision:\n  camera_config:\n    laser_port: /dev/ttyUSB3\n")
    config = _harness.load_local_config(
        "vision", path=base_config, require=("camera_config.laser_port",)
    )
    assert (
        config["camera_config"]["laser_port"] == "/dev/ttyUSB3"
    ), f"The overlay-provided required value must be loaded: {config}"


def test_non_mapping_overlay_section_raises(
    base_config: str, local_overlay: _OverlayWriter
) -> None:
    """An overlay section that is not a mapping is rejected with its type."""
    local_overlay("vision: 5\n")
    with pytest.raises(
        _harness.LocalConfigError, match=r"'vision'.*must be a mapping.*int"
    ):
        _harness.load_local_config("vision", path=base_config)


def _null_paths(
    node: Any, prefix: tuple[Any, ...] = ()
) -> Iterator[tuple[Any, ...]]:
    """Yield the path of every null value in a nested dict/list structure."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield from _null_paths(value, (*prefix, key))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            yield from _null_paths(item, (*prefix, index))
    elif node is None:
        yield prefix


def _resolve(node: Any, path: tuple[Any, ...]) -> Any:
    """Follow a _null_paths-style path into a nested structure, or None."""
    for segment in path:
        if isinstance(segment, int):
            if not isinstance(node, list) or segment >= len(node):
                return None
            node = node[segment]
        else:
            if not isinstance(node, dict) or segment not in node:
                return None
            node = node[segment]
    return node


def _committed_configs() -> list[tuple[str, Path]]:
    """Every committed diagnostics config and its overlay section name."""
    pairs = [
        (path.stem, path)
        for path in sorted(CONFIGS_DIR.glob("*.yaml"))
        if path.stem != "local"  # the git-ignored overlay itself
    ]
    pairs.append(
        (
            "dashboard",
            REPO_ROOT / "tests/hw_diagnostics/dashboard/configs/dashboard.yaml",
        )
    )
    # The node-validation camera config shares the "vision" overlay section.
    pairs.append(
        (
            "vision",
            REPO_ROOT
            / "tests/node_validation/vision_launcher/configs/vision.yaml",
        )
    )
    return pairs


def test_example_overlay_parses_as_mapping() -> None:
    """local.yaml.example is valid YAML with one section per config name."""
    example = dict(gg.load_configuration(str(EXAMPLE_PATH)))
    assert example, "local.yaml.example must parse to a non-empty mapping"
    non_mappings = [k for k, v in example.items() if not isinstance(v, dict)]
    assert (
        not non_mappings
    ), f"Every top-level example section must be a mapping: {non_mappings}"


@pytest.mark.parametrize(
    ("name", "path"),
    _committed_configs(),
    ids=[str(p.relative_to(REPO_ROOT)) for _, p in _committed_configs()],
)
def test_example_covers_every_committed_sentinel(name: str, path: Path) -> None:
    """Every null sentinel in a committed config has a filled-in example.

    This is the fresh-install guarantee: whatever a script can demand via
    the local-config error is spelled out, with a placeholder value, in
    local.yaml.example -- the template cannot drift from the configs.
    """
    committed = dict(gg.load_configuration(str(path)))
    example = dict(gg.load_configuration(str(EXAMPLE_PATH)))
    for null_path in _null_paths(committed):
        dotted = ".".join(str(segment) for segment in (name, *null_path))
        value = _resolve(example.get(name), null_path)
        assert value is not None, (
            f"Sentinel '{dotted}' in {path.relative_to(REPO_ROOT)} has no "
            "filled-in value in local.yaml.example; add it there so a fresh "
            "install can copy the template and fill it in"
        )
