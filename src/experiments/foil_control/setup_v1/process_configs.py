"""Process configs builder for foil_control (setup_v1).

The foil and the load cell run on the shared device configs as they are
(``shared/configs/kstx06plus.yaml`` and ``load_cell.yaml``): the foil's
joints, signs and limits, and the load cell's node and noise, are the
devices', not the experiment's.
"""

from __future__ import annotations

from typing import Any

from experiments.foil_control.setup_v1.configs.network import Nodes
from experiments.shared.composition import load_shared_config


def build_process_configs() -> dict[str, dict[str, Any]]:
    """Assemble the process configs for a foil_control run.

    Returns:
        Mapping from node name to its process config: the foil and the
        load cell.
    """
    return {
        Nodes.FOIL: {
            "type": "foil",
            "launch_fn_name": "launch_actuator",
            "config": load_shared_config("kstx06plus"),
        },
        Nodes.LOADCELL: {
            "type": "loadcell",
            "launch_fn_name": "launch_load_cell",
            "config": load_shared_config("load_cell"),
        },
    }
