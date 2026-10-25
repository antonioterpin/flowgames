"""Store a run's FlowGames events, camera pairs and flow fields locally.

An experiment's ``storage`` config section turns on the vision node's
periodic full-payload capture (:func:`storage_log_full_s`) and
:func:`attach_run_storage` writes every FlowGames event to the run's output
folder: ``log.jsonl`` with the metrics and the paths of the captured
payloads, the camera pairs under ``images/`` and the flow fields under
``vector_fields/``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import goggles as gg

__all__ = ["attach_run_storage", "storage_log_full_s"]


def storage_log_full_s(
    storage: Mapping[str, Any],
) -> dict[str, float | None] | None:
    """The vision node's ``log_full_s`` capture periods for a run's storage.

    Args:
        storage: The ``storage`` section: ``enabled``, and the capture
            periods ``image_period_s`` / ``flow_period_s`` in seconds
            (null captures none of that stream).

    Returns:
        ``{"image": ..., "flow": ...}`` periods when storage is enabled,
        else None (no capture).
    """
    if not storage.get("enabled"):
        return None
    return {
        "image": storage.get("image_period_s"),
        "flow": storage.get("flow_period_s"),
    }


def attach_run_storage(output_dir: str, *, experiment: str) -> None:
    """Store every FlowGames event of the run in its output folder.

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
        scopes=["flowgames"],
    )
