"""Store a run's FlowGames events, camera pairs and flow fields locally.

An experiment's ``storage`` config section turns on the vision node's
periodic full-payload capture (:func:`storage_vision_overrides`) and
:func:`attach_run_storage` writes every FlowGames event to the run's output
folder: ``log.jsonl`` with the metrics and the paths of the captured
payloads, the camera pairs under ``images/`` and the flow fields under
``vector_fields/``. ``storage.wandb_payloads`` says whether the captured
payloads also reach W&B; when False they travel on the
:data:`flowgames.logging.PAYLOAD_SCOPE` tree, which only the run's local
storage records.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import goggles as gg

from flowgames.logging import PAYLOAD_SCOPE

__all__ = ["attach_run_storage", "storage_vision_overrides"]


def storage_vision_overrides(storage: Mapping[str, Any]) -> dict[str, Any]:
    """The vision-node settings that capture payloads for a run's storage.

    Args:
        storage: The ``storage`` section: ``enabled``, the capture periods
            ``image_period_s`` / ``flow_period_s`` in seconds (null captures
            none of that stream), and ``wandb_payloads`` (default True),
            whether the captured payloads also reach W&B.

    Returns:
        ``log_full_s`` and ``log_full_wandb`` for the vision config when
        storage is enabled, else an empty mapping (no capture).
    """
    if not storage.get("enabled"):
        return {}
    return {
        "log_full_s": {
            "image": storage.get("image_period_s"),
            "flow": storage.get("flow_period_s"),
        },
        "log_full_wandb": bool(storage.get("wandb_payloads", True)),
    }


def attach_run_storage(output_dir: str, *, experiment: str) -> None:
    """Store every FlowGames event of the run in its output folder.

    Covers both the ``flowgames`` tree and the payloads kept out of W&B on
    the :data:`~flowgames.logging.PAYLOAD_SCOPE` tree.

    Args:
        output_dir: The run's output folder.
        experiment: The experiment's name, part of the handler's name.
    """
    gg.attach(
        # goggles keeps one handler per name, so each run folder gets its
        # own: a multirun's jobs share the process.
        gg.LocalStorageHandler(
            path=Path(output_dir), name=f"{experiment}:{output_dir}"
        ),
        scopes=["flowgames", PAYLOAD_SCOPE],
    )
