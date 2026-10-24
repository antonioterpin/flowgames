"""Run identity and verified reuse of Goggles episode records."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import flowgym
import goggles as gg
import jax

from .config import Study
from .storage import read_artifact, read_events

GPU_FLAGS = (
    "--xla_gpu_deterministic_ops=true",
    "--xla_gpu_exclude_nondeterministic_ops=true",
    "--xla_gpu_enable_scatter_determinism_expander=true",
)


def file_digest(path: Path) -> str:
    """Hash a file without loading large image caches into memory.

    Args:
        path: File to hash.

    Returns:
        SHA256 digest of its bytes.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(value: Any) -> str:
    """Hash a JSON-serializable configuration or result identity.

    Args:
        value: Object to encode canonically.

    Returns:
        SHA256 digest of the sorted JSON representation.
    """
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def prepare_run(study: Study, root: Path, *, logger: gg.GogglesLogger) -> str:
    """Record the resolved study and reject incompatible output reuse.

    Args:
        study: Resolved experiment settings.
        root: Run directory, shared by collection, training and evaluation.
        logger: Caller-configured destination for new run metadata.

    Returns:
        Content identity used by every episode and checkpoint.

    Raises:
        ValueError: If GPU determinism flags or existing run settings differ.
    """
    flags = os.environ.get("XLA_FLAGS", "").split()
    if jax.default_backend() == "gpu" and any(
        f not in flags for f in GPU_FLAGS
    ):
        raise ValueError("Set XLA_FLAGS before launch: " + " ".join(GPU_FLAGS))
    repo = Path(__file__).resolve().parents[3]
    files = sorted(
        [
            *Path(__file__).parent.glob("*.py"),
            *(repo / "src/flowgames").rglob("*.py"),
            repo / "uv.lock",
        ]
    )
    identity = {
        "study": asdict(study),
        "sources": {str(p.relative_to(repo)): file_digest(p) for p in files},
        "flowgym_sources": {
            str(p.relative_to(Path(flowgym.__file__).parent)): file_digest(p)
            for p in sorted(Path(flowgym.__file__).parent.rglob("*.py"))
        },
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "flow-gym-suite",
                "jax",
                "jaxlib",
                "synthpix",
                "numpy",
                "flax",
                "optax",
                "orbax-checkpoint",
                "robo-goggles",
            )
        },
        "python": platform.python_version(),
        "devices": [d.device_kind for d in jax.devices()],
        "xla_flags": flags,
        "jax_enable_x64": jax.config.read("jax_enable_x64"),
    }
    signature = digest(identity)
    try:
        record = read_artifact(root, "run")
    except FileNotFoundError:
        record = None
    if record is not None:
        if record["identity"] != signature:
            raise ValueError(
                f"Run configuration or implementation changed: {root}"
            )
    else:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        logger.artifact(
            {
                "identity": signature,
                "git_commit": commit,
                "git_dirty": bool(dirty),
                **identity,
            },
            step=0,
            name="run",
            format="json",
            async_mode=False,
        )
    return signature


def completed(path: Path, identity: str) -> dict[str, Any] | None:
    """Reuse an episode only when its identity and all output hashes match.

    Args:
        path: Episode directory.
        identity: Expected method, seed, run and checkpoint identity.

    Returns:
        Verified episode summary, or None for an incomplete episode.

    Raises:
        ValueError: If completed output is stale or corrupted.
    """
    marker = path / "artifacts/summary_0.json"
    if not marker.exists():
        return None
    try:
        result = read_artifact(path, "summary")
    except FileNotFoundError:
        return None
    events = [
        e
        for e in read_events(path)
        if not (e["kind"] == "artifact" and e.get("extra.name") == "summary")
    ]
    if (
        result["identity"] != identity
        or result["events"] != digest(events)
        or any(
            not (path / name).is_file() or file_digest(path / name) != checksum
            for name, checksum in result["files"].items()
        )
    ):
        raise ValueError(f"Episode identity or data mismatch: {path}")
    return result


def read_episode(
    path: Path,
    run_identity: str,
    seed: int,
    method: str,
    *,
    checkpoint: str | None = None,
    save_images: bool = False,
    save_fields: bool = False,
) -> dict[str, Any]:
    """Read an intact episode belonging to the caller's campaign and slot.

    Args:
        path: Completed episode directory.
        run_identity: Expected campaign identity.
        seed: Expected episode seed.
        method: Expected feedback policy.
        checkpoint: Expected selected ART checkpoint digest, if applicable.
        save_images: Whether collection requested image pairs.
        save_fields: Whether evaluation requested spatial snapshots.

    Returns:
        Verified episode summary.

    Raises:
        FileNotFoundError: If the episode is incomplete or absent.
        ValueError: If its identity, metadata or recorded data disagree.
    """
    identity = digest(
        [run_identity, seed, method, checkpoint, save_images, save_fields]
    )
    result = completed(path, identity)
    if result is None:
        raise FileNotFoundError(f"Missing completed episode: {path}")
    if (
        result["run_identity"] != run_identity
        or result["episode"]["seed"] != seed
        or result["method"] != method
        or result["checkpoint"] != checkpoint
    ):
        raise ValueError(f"Episode metadata mismatch: {path}")
    return result
