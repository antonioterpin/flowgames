"""Train and restore a FlowGym ART of PIV selection agent."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import goggles as gg
import jax
import jax.numpy as jnp
import numpy as np
from flax.core import FrozenDict, freeze, unfreeze
from flowgym.checkpointing import CheckpointConfig, Checkpointer
from flowgym.common.base.trainable_state import NNEstimatorTrainableState
from flowgym.flow.art_of_piv.estimator import ArtOfPIVEstimator
from flowgym.make import load_model, make_manager
from flowgym.types import CachePayload, SupervisedExperience

from flowgames.vision.estimators import PairEstimator

from .config import Study, load
from .storage import digest, file_digest, read_artifact

if TYPE_CHECKING:
    from .iterative_study import CachedDataset


def build_router(study: Study, directory: Path) -> ArtOfPIVEstimator:
    """Build a classifier with the ordered DIS configurations.

    Args:
        study: Estimator library and router training settings.
        directory: Destination for the resolved selectable library.

    Returns:
        FlowGym ART of PIV estimator using cached classification errors.
    """
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "estimators.yaml"
    gg.save_configuration(
        gg.PrettyConfig(
            estimators=list(
                study.estimators[: getattr(study, "selectable_count", 2)]
            )
        ),
        str(path),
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


def validate_split(
    training: CachedDataset,
    validation: CachedDataset,
    unit: str = "recordings",
) -> None:
    """Reject shared recordings or frames according to the declared split."""
    if unit == "recordings":
        if training.seeds & validation.seeds:
            raise ValueError(
                "Training and validation episodes must be disjoint"
            )
    elif unit == "frames":
        left = getattr(training, "frame_ids", None)
        right = getattr(validation, "frame_ids", None)
        if not left or not right:
            raise ValueError("Frame validation requires frame identities")
        if left & right:
            raise ValueError("Training and validation frames must be disjoint")
    else:
        raise ValueError(f"Unknown validation unit: {unit}")


def transfer_router_params(
    params: FrozenDict | dict[str, Any],
    previous: FrozenDict | dict[str, Any],
    names: list[str],
    previous_names: list[str],
) -> FrozenDict | dict[str, Any]:
    """Reuse the encoder and match each estimator's complete output head."""
    if len(set(names)) != len(names) or len(set(previous_names)) != len(
        previous_names
    ):
        raise ValueError("Estimator names must be unique for weight transfer")
    result, old = unfreeze(params), unfreeze(previous)
    expected = {"encoder", *(f"head_{i}" for i in range(len(names)))}
    old_expected = {
        "encoder",
        *(f"head_{i}" for i in range(len(previous_names))),
    }
    if set(result) != expected or set(old) != old_expected:
        raise ValueError("Unsupported selector parameter structure")
    mapping = {"encoder": "encoder"}
    for index, name in enumerate(names):
        if name in previous_names:
            mapping[f"head_{index}"] = f"head_{previous_names.index(name)}"

    def shapes(tree: dict[str, Any]) -> dict[str, Any]:
        return jax.tree.map(lambda value: value.shape, tree)

    for target, source in mapping.items():
        if shapes(result[target]) != shapes(old[source]):
            raise ValueError(f"Incompatible selector parameters: {target}")
        result[target] = old[source]
    return freeze(result) if isinstance(params, FrozenDict) else result


def warm_start_router(
    state: NNEstimatorTrainableState,
    study: Study,
    previous_study: Study,
    directory: Path,
) -> NNEstimatorTrainableState:
    """Transfer selected weights and initialize optimizer moments anew."""
    checkpoint, _ = selected_checkpoint(previous_study, directory)
    model = build_router(previous_study, directory)
    template = model.create_trainable_state(
        jnp.zeros((1, study.camera.size, study.camera.size)),
        jax.random.PRNGKey(0),
    )
    previous = load_model(checkpoint, template)
    params = transfer_router_params(
        state.params,
        previous.params,
        [entry["name"] for entry in study.estimators[: study.selectable_count]],
        [
            entry["name"]
            for entry in previous_study.estimators[
                : previous_study.selectable_count
            ]
        ],
    )
    return state.replace(params=params, opt_state=state.tx.init(params))


def train(
    study: Study,
    training: CachedDataset,
    validation: CachedDataset,
    seed: int,
    directory: Path,
    *,
    logger: gg.GogglesLogger,
    validation_unit: str = "recordings",
    warm_start: tuple[Study, Path] | None = None,
) -> dict[str, Any]:
    """Train or resume one router, selecting checkpoints by validation EPE.

    Args:
        study: Router and optimizer settings.
        training: Training image pairs and cached estimation errors.
        validation: Held-out validation pairs.
        seed: Initialization and batch-sampling seed.
        directory: Checkpoint and learning-curve directory.
        logger: Caller-configured destination for metrics and artifacts.
        validation_unit: Require disjoint recordings or disjoint frames.
        warm_start: Previous study and checkpoint directory for weight transfer.

    Returns:
        Best checkpoint step, validation EPE and completion step.

    Raises:
        ValueError: If the declared recording or frame split overlaps.
        FloatingPointError: If training or validation produces nonfinite values.
        RuntimeError: If training finishes without a validated checkpoint.
    """
    validate_split(training, validation, validation_unit)
    model = build_router(study, directory)
    config = study.training
    state = model.create_trainable_state(
        jnp.zeros((config.batch_size, study.camera.size, study.camera.size)),
        jax.random.PRNGKey(seed),
    )
    start, checkpoints = 0, directory / "checkpoints"
    if checkpoints.exists():
        with make_manager(checkpoints) as manager:
            latest = manager.latest_step()
        if latest is not None:
            state = cast(
                NNEstimatorTrainableState,
                load_model(checkpoints / str(latest), state, "resume"),
            )
            start = latest
    if start == 0 and warm_start is not None:
        state = warm_start_router(state, study, *warm_start)
    rng = np.random.default_rng(seed)
    for _ in range(start):
        rng.integers(0, len(training.errors), config.batch_size)
    train_step = jax.jit(model.create_supervised_train_step())
    predict = jax.jit(
        lambda st, pairs: jnp.argmax(
            model.q_estimate(pairs[:, 0], pairs[:, 1], st), -1
        )
    )

    def validation_error(current: NNEstimatorTrainableState) -> float:
        errors = []
        for offset in range(0, len(validation.errors), config.batch_size):
            ids = np.arange(
                offset, min(offset + config.batch_size, len(validation.errors))
            )
            choices = np.asarray(predict(current, validation.pairs(ids)))
            errors.extend(validation.errors[ids, choices].tolist())
        value = float(np.mean(errors))
        if not np.isfinite(value):
            raise FloatingPointError("Nonfinite validation result")
        return value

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
        if start == 0 and warm_start is not None:
            metrics = {"mean_epe": validation_error(state)}
            checkpointer.on_validation(state, 0, metrics)
            logger.push(metrics, step=0, async_mode=False)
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
                    epe_mask=np.ones_like(training.errors[indices], dtype=bool),
                ),
            )
            loss, state, _ = train_step(state, experience)
            if (
                step == 1
                or step % config.validation_interval == 0
                or step == config.steps
            ):
                mean_epe = validation_error(state)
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


def deployed_selector(
    directory: Path, base: Path, selected: dict[str, Any]
) -> PairEstimator | None:
    """Load a deployment's selector, or ``None`` for a fixed library.

    Args:
        directory: Resolved deployment directory holding ``config.yaml``.
        base: Study root the selector checkpoint is relative to.
        selected: The deployment's ``selected.json`` contents.

    Returns:
        The jitted selector, or ``None`` when the deployment has none.
    """
    if not selected["selector"]:
        return None
    selector, _ = load_selector(
        load(directory / "config.yaml"), base / selected["selector"]
    )
    return selector


def selector_choices(
    selector: PairEstimator | None, dataset: CachedDataset
) -> np.ndarray:
    """Pick the selector's library index for every cached pair.

    Args:
        selector: Selector from :func:`deployed_selector`, or ``None``.
        dataset: Cached pairs exposing ``pairs`` and ``errors``.

    Returns:
        Library indices, all zero when there is no selector.
    """
    choices = np.zeros(len(dataset.errors), dtype=np.int32)
    if selector is not None:
        for i in range(len(choices)):
            pair = dataset.pairs(np.array([i]))[0]
            choices[i] = int(selector(pair[0], pair[1]))
    return choices
