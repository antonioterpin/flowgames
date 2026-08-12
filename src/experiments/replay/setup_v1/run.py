r"""Hydra entry point for the replay experiment (setup_v1).

Loads a pre-recorded action sequence and replays it on the shared
MyActuator CAN bus. One :func:`launch_replay_agent` streams commands
to every configured motor at once, keyed by CAN id.

Thin dispatcher: the composed config is executed by
:mod:`experiments.replay.setup_v1.run_one` in an isolated child process
(:mod:`experiments.shared.isolated_run`). The dispatcher catches
Ctrl-C / SIGTERM and reaps the child's whole process group -- SIGTERM
first so the run's ordered teardown (motors stopped, logs flushed)
still executes, SIGKILL only after the grace below -- so an
interrupted replay can never orphan its component tree.
"""

from __future__ import annotations

import hydra
from omegaconf import DictConfig

from experiments.shared.isolated_run import run_resolved_config

_RUN_ONE_MODULE = "experiments.replay.setup_v1.run_one"

# The child's ordered teardown legitimately takes minutes on hardware:
# the environment joins each component process with a 120 s budget
# (slow goggles log flushing), then W&B syncs. A grace shorter than
# that SIGKILLs a healthy teardown and recreates the abrupt-exit
# problem the isolation exists to prevent.
_TEARDOWN_GRACE_S = 180.0


def dispatch(cfg: DictConfig) -> None:
    """Run one composed replay configuration in an isolated child.

    Args:
        cfg: Hydra-composed replay config, serialized for the child.
    """
    run_resolved_config(
        cfg,
        run_one_module=_RUN_ONE_MODULE,
        temp_prefix="replay_v1_",
        grace_s=_TEARDOWN_GRACE_S,
        label="replay_v1",
    )


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Dispatch one replay session to its isolated child."""
    dispatch(cfg)


if __name__ == "__main__":
    main()
