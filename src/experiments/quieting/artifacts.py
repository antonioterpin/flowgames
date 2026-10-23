"""Run identity, atomic metadata and verified episode reuse."""

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

import flowgym
import jax

from .config import Study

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


def write_json(path: Path, value: Any) -> None:
    """Publish complete JSON metadata with an atomic rename.

    Args:
        path: Destination file.
        value: JSON-serializable payload.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_run(study: Study, root: Path) -> str:
    """Record the resolved study and reject incompatible output reuse.

    Args:
        study: Resolved experiment settings.
        root: Run directory, shared by collection, training and evaluation.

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
    path = root / "run.json"
    if path.exists():
        if json.loads(path.read_text())["identity"] != signature:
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
        write_json(
            path,
            {
                "identity": signature,
                "git_commit": commit,
                "git_dirty": bool(dirty),
                **identity,
            },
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
    marker = path / "summary.json"
    if not marker.exists():
        return None
    result = json.loads(marker.read_text())
    if result["identity"] != identity or any(
        not (path / name).is_file() or file_digest(path / name) != checksum
        for name, checksum in result["files"].items()
    ):
        raise ValueError(f"Episode identity or data mismatch: {path}")
    return result
