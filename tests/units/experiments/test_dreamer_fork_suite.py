"""Run the DreamerV3 fork's own test suite against the pinned submodule.

The finite-run lifecycle, episode-boundary checkpoints, policy precompile,
and policy sync schedule FlowGames relies on are implemented and tested in
the fork. Running its suite here keeps the submodule pointer honest: a bump
to a fork commit whose tests fail, or a checkout whose tests no longer run,
fails FlowGames' own gate.
"""

from __future__ import annotations

import subprocess
import sys

from experiments.drag_control.shared.agents.dreamer.paths import (
    DREAMERV3_ROOT,
)

# The fork's tests, relative to its root; upstream's own test modules
# predate the zerofun -> portal rename and are not collected.
_FORK_TESTS: tuple[str, ...] = (
    "embodied/tests/test_configs.py",
    "embodied/tests/test_from_gym.py",
    "embodied/tests/test_float_images.py",
    "embodied/tests/test_jax_agent_options.py",
    "embodied/tests/test_parallel_lifecycle.py",
    "embodied/tests/test_policy_precompile.py",
    "embodied/tests/test_policy_sync.py",
)


def test_pinned_fork_suite_passes() -> None:
    """The fork's tests pass from its root with FlowGames' environment."""
    missing = [
        rel for rel in _FORK_TESTS if not (DREAMERV3_ROOT / rel).is_file()
    ]
    assert not missing, f"The pinned fork must ship its tests: {missing}"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:randomly",
            # FlowGames' own addopts (coverage, markers) do not apply to
            # the fork's suite.
            "-o",
            "addopts=",
            *_FORK_TESTS,
        ],
        cwd=DREAMERV3_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, (
        "The pinned DreamerV3 fork's tests must pass:\n"
        f"{result.stdout[-4000:]}\n{result.stderr[-2000:]}"
    )
