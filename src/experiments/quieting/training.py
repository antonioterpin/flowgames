"""Train the FlowGym ART of PIV classifier on cached teacher trajectories."""

from pathlib import Path
from typing import Any, cast

import cv2
import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
from flowgym.checkpointing import CheckpointConfig, Checkpointer
from flowgym.common.base.trainable_state import NNEstimatorTrainableState
from flowgym.flow.art_of_piv.estimator import ArtOfPIVEstimator
from flowgym.make import load_model, make_manager
from flowgym.types import CachePayload, SupervisedExperience
from numpy.typing import NDArray

from flowgames.vision.estimators import PairEstimator

from .artifacts import digest, file_digest, read_episode
from .config import Study
from .recording import read_trajectory
from .storage import read_artifact, read_events


def select_seed(study: Study, root: Path) -> int:
    """Choose the training seed whose evaluation saves spatial snapshots.

    Args:
        study: Declared training initializations in tie-breaking order.
        root: Completed experiment directory.

    Returns:
        Seed with the lowest selected-checkpoint validation EPE.
    """
    return min(
        study.training.seeds,
        key=lambda seed: read_artifact(
            root / "training" / f"seed{seed}", "result"
        )["validation_epe"],
    )


class Dataset:
    """Recorded PNG frames and cached per-specialist whole-frame EPE."""

    def __init__(
        self, study: Study, root: Path, split: str, run_identity: str
    ) -> None:
        """Open the campaign's declared teacher episodes without their images.

        Args:
            study: Declared episode seeds and teacher policies.
            root: Campaign directory containing the collected data.
            split: Dataset split to read.
            run_identity: Expected campaign identity.

        Raises:
            FileNotFoundError: If a declared episode is absent or incomplete.
            ValueError: If episode identities, images or labels disagree.
        """
        self.frames: list[list[Path]] = []
        errors = []
        self.seeds: set[int] = set()
        episodes = (
            (seed, method)
            for seed in study.splits[split]
            for method in study.teachers
        )
        for seed, method in episodes:
            path = root / "data" / split / f"{seed}-{method}"
            read_episode(path, run_identity, seed, method, save_images=True)
            self.seeds.add(seed)
            frames = sorted(
                (path / "images").glob("frame_*.png"),
                key=lambda p: int(p.stem.rsplit("_", 1)[1]),
            )
            epe = read_trajectory(path)["epe"][:, :2]
            if len(frames) != len(epe) + 1:
                raise ValueError(f"Image/label length mismatch: {path}")
            self.frames.append(frames)
            errors.append(epe)
        if not errors:
            raise ValueError("No teacher episodes were collected")
        self.offsets = np.r_[0, np.cumsum([len(e) for e in errors])]
        self.errors = np.concatenate(errors).astype(np.float32)

    def pairs(self, indices: NDArray[np.integer]) -> jax.Array:
        """Load an indexed batch of adjacent image pairs.

        Args:
            indices: Global frame-pair indices in this split.

        Returns:
            Float32 images in (batch, pair, y, x) order.
        """
        episodes = np.searchsorted(self.offsets[1:], indices, side="right")
        local = indices - self.offsets[episodes]
        return jnp.asarray(
            np.stack(
                [
                    np.stack(
                        [
                            _read_frame(path)
                            for path in self.frames[e][i : i + 2]
                        ]
                    )
                    for e, i in zip(episodes, local, strict=True)
                ]
            ),
            dtype=jnp.float32,
        )


def build_router(study: Study, directory: Path) -> Any:
    """Build the standard FlowGym classifier with the two selectable DISs.

    Args:
        study: Estimator library and router training settings.
        directory: Destination for the resolved selectable library.

    Returns:
        FlowGym ART of PIV estimator using cached classification errors.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "estimators.yaml"
    gg.save_configuration(
        gg.PrettyConfig(estimators=list(study.estimators[:2])), str(path)
    )
    return ArtOfPIVEstimator(
        router_config=study.training.router,
        estimators_list_path=str(path),
        initialize_estimators=False,
        use_last_estimate=False,
        training_mode="classification",
        train_type="supervised",
        loss_config={
            "name": "softmax_cross_entropy_with_integer_labels",
            "reduction": "mean",
        },
        optimizer_config={
            "name": "adam",
            "hyperparams": {"learning_rate": study.training.learning_rate},
        },
    )


def train(
    study: Study,
    training: Dataset,
    validation: Dataset,
    seed: int,
    directory: Path,
    *,
    logger: gg.GogglesLogger,
) -> dict[str, Any]:
    """Train or resume one router, selecting checkpoints by validation EPE.

    Args:
        study: Router and optimizer settings.
        training: Training teacher trajectories.
        validation: Disjoint validation teacher trajectories.
        seed: Initialization and batch-sampling seed.
        directory: Checkpoint and learning-curve directory.
        logger: Caller-configured destination for metrics and artifacts.

    Returns:
        Best checkpoint step, validation EPE and completion step.

    Raises:
        ValueError: If training and validation share episode seeds.
        FloatingPointError: If training or validation produces nonfinite values.
        RuntimeError: If training finishes without a validated checkpoint.
    """
    if training.seeds & validation.seeds:
        raise ValueError("Training and validation episodes must be disjoint")
    model = build_router(study, directory)
    config = study.training
    state = model.create_trainable_state(
        jnp.zeros((config.batch_size, study.camera.size, study.camera.size)),
        jax.random.PRNGKey(seed),
    )
    checkpoints = directory / "checkpoints"
    start = 0
    if checkpoints.exists():
        with make_manager(checkpoints) as manager:
            latest = manager.latest_step()
        if latest is not None:
            state = cast(
                NNEstimatorTrainableState,
                load_model(checkpoints / str(latest), state, "resume"),
            )
            start = latest
    rng = np.random.default_rng(seed)
    for _ in range(start):
        rng.integers(0, len(training.errors), config.batch_size)
    train_step = jax.jit(model.create_supervised_train_step())
    predict = jax.jit(
        lambda st, pairs: jnp.argmax(
            model.q_estimate(pairs[:, 0], pairs[:, 1], st), -1
        )
    )
    logger.artifact(
        {"step": start},
        step=start,
        name="resume",
        format="json",
        async_mode=False,
    )
    keys = jax.random.split(jax.random.PRNGKey(seed + 100), config.batch_size)
    with Checkpointer(
        directory, model, config=CheckpointConfig(metric_key="mean_epe")
    ) as checkpointer:
        for step in range(start + 1, config.steps + 1):
            indices = rng.integers(0, len(training.errors), config.batch_size)
            pairs = training.pairs(indices)
            experience = SupervisedExperience(
                state={"keys": keys},
                obs=(pairs[:, 0], pairs[:, 1]),
                ground_truth=jnp.zeros((config.batch_size, 1, 1, 2)),
                cache_payload=CachePayload(
                    has_precomputed_errors=True,
                    epe_all=training.errors[indices],
                    epe_mask=np.ones((config.batch_size, 2), dtype=bool),
                ),
            )
            loss, state, _ = train_step(state, experience)
            if (
                step == 1
                or step % config.validation_interval == 0
                or step == config.steps
            ):
                errors = []
                for offset in range(
                    0, len(validation.errors), config.batch_size
                ):
                    ids = np.arange(
                        offset,
                        min(offset + config.batch_size, len(validation.errors)),
                    )
                    choices = np.asarray(predict(state, validation.pairs(ids)))
                    errors.extend(validation.errors[ids, choices].tolist())
                mean_epe = float(np.mean(errors))
                if not np.isfinite([float(loss), mean_epe]).all():
                    raise FloatingPointError(
                        f"Nonfinite training result at step {step}"
                    )
                metrics = {"mean_epe": mean_epe}
                checkpointer.on_validation(state, step, metrics)
                checkpointer.save_periodic(state, step)
                logger.push(
                    {"loss": float(loss), **metrics},
                    step=step,
                    async_mode=False,
                )
        best = checkpointer.best_step
        result = {
            "step": config.steps,
            "best_step": best,
            "validation_epe": checkpointer.best_metric,
        }
    if best is None:
        raise RuntimeError("No validation-selected checkpoint was saved")
    logger.artifact(
        result,
        step=config.steps,
        name="result",
        format="json",
        async_mode=False,
    )
    return result


def selected_checkpoint(study: Study, directory: Path) -> tuple[Path, str]:
    """Locate and hash the validation-selected checkpoint without loading it.

    Args:
        study: Model and image configuration.
        directory: Completed training directory.

    Returns:
        Selected checkpoint directory and content digest.

    Raises:
        ValueError: If training has not reached the configured final step.
        FileNotFoundError: If the selected checkpoint has no saved state.
    """
    result = read_artifact(directory, "result")
    if result["step"] != study.training.steps:
        raise ValueError(f"Training is incomplete: {directory}")
    checkpoint = directory / "checkpoints" / str(result["best_step"])
    files = {
        str(p.relative_to(checkpoint)): file_digest(p)
        for p in sorted(checkpoint.rglob("*"))
        if p.is_file()
    }
    if not files:
        raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint}")
    return checkpoint, digest(files)


def load_selector(study: Study, directory: Path) -> tuple[PairEstimator, str]:
    """Restore the validation-selected router for image-only inference.

    Args:
        study: Model and image configuration.
        directory: Completed training directory.

    Returns:
        Compiled specialist selector and checkpoint digest.

    Raises:
        ValueError: If training has not reached the configured final step.
        FileNotFoundError: If the selected checkpoint has no saved state.
    """
    checkpoint, signature = selected_checkpoint(study, directory)
    model = build_router(study, directory)
    template = model.create_trainable_state(
        jnp.zeros((1, study.camera.size, study.camera.size)),
        jax.random.PRNGKey(0),
    )
    state = cast(NNEstimatorTrainableState, load_model(checkpoint, template))
    selector = jax.jit(
        lambda previous, current: jnp.argmax(
            model.q_estimate(previous[None], current[None], state)[0]
        )
    )
    return selector, signature


def _read_frame(path: Path) -> NDArray[np.uint8]:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot decode collected frame: {path}")
    return np.asarray(image, dtype=np.uint8)


def read_history(directory: Path) -> list[dict[str, Any]]:
    """Read training metrics, discarding events rolled back by a resume."""
    history = []
    for event in read_events(directory):
        if event["kind"] == "artifact" and event.get("extra.name") == "resume":
            history = [row for row in history if row["step"] <= event["step"]]
        elif event["kind"] == "metric" and "mean_epe" in event["payload"]:
            history.append({"step": event["step"], **event["payload"]})
    return history
