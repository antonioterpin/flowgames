"""Create a study directory from the published tracking configuration."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import goggles as gg
import yaml

from .storage import write_json

logger = gg.get_logger(__name__, scope="flowgames.channel_tracking")


def prepare(
    root: Path, *, gpu_ids: Sequence[int] = (0,), source: Path | None = None
) -> Path:
    """Freeze configurations and reserve a separate output directory."""
    root = Path(root).resolve()
    if root.exists():
        raise FileExistsError(f"Study directory already exists: {root}")
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("Choose distinct GPU indices")
    templates = Path(__file__).parent / "configs"
    protocol = json.loads((templates / "protocol.json").read_text())
    if source is not None:
        source = Path(source).resolve()
        if (
            json.loads((source / "state.json").read_text())["stage"]
            != "Complete"
        ):
            raise ValueError("The source study must be complete")
        protocol = json.loads((source / "protocol.json").read_text())
        if "art" not in protocol["methods"]:
            raise ValueError("The source study must include ART of PIV")
    protocol["gpu_ids"] = list(gpu_ids)
    protocol["collection_workers"] = len(gpu_ids)
    root.mkdir(parents=True)
    if source is None:
        for name in ("candidates.json", "timing.json"):
            (root / name).write_bytes((templates / name).read_bytes())
        raw = yaml.safe_load((templates / "tracking.yaml").read_text())
        raw["output"] = str(root)
        (root / "environment.yaml").write_text(yaml.safe_dump(raw))
        base = {key: raw[key] for key in ("task", "camera", "controller")}
        base.update(
            training=yaml.safe_load((templates / "training.yaml").read_text()),
            estimators=[raw["estimator"]],
            selectable_count=1,
        )
        (root / "base.yaml").write_text(yaml.safe_dump(base))
        write_json(
            root / "eligible.json",
            [
                row["id"]
                for row in json.loads((root / "candidates.json").read_text())
            ],
        )
    else:
        for name in (
            "candidates.json",
            "eligible.json",
            "timing.json",
            "environment.yaml",
            "base.yaml",
        ):
            (root / name).write_bytes((source / name).read_bytes())
        protocol["art_source"] = str(source)
        protocol["rollout_seed_registry"] = str(source / "rollout_seeds.json")
        protocol["rollout_seed_namespace"] = root.name
    write_json(root / "protocol.json", protocol)
    return root


def main() -> None:
    """Prepare either the iterative study or its fixed-on-ART comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0])
    parser.add_argument("--fixed-on-art", type=Path, metavar="COMPLETED_STUDY")
    args = parser.parse_args()
    logger.info(
        str(prepare(args.root, gpu_ids=args.gpus, source=args.fixed_on_art))
    )


if __name__ == "__main__":
    main()
