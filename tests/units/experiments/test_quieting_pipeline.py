"""Small CPU runs of collection, training, checkpoint resume and evaluation."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.quieting.artifacts import completed, prepare_run
from experiments.quieting.campaign import local_logging, run_episode
from experiments.quieting.config import Study, load_study
from experiments.quieting.episode import BASELINES
from experiments.quieting.metrics import score
from experiments.quieting.pipeline import run
from experiments.quieting.recording import read_trajectory
from experiments.quieting.sensitivity import rescore, run_cases
from experiments.quieting.storage import read_artifact, read_events
from experiments.quieting.training import Dataset, read_history, train

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def completed_run(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Study, Path]:
    """Collect, train and evaluate a small study using the real components."""
    study = load_study(Path("src/experiments/quieting/configs/nominal.yaml"))
    study = replace(
        study,
        task=replace(
            study.task,
            grid=32,
            fine_mode=4,
            dt=0.01,
            cadence=0.02,
            horizon=0.04,
            initial_broad=0.1,
        ),
        camera=replace(study.camera, size=32, diameter=1.5),
        training=replace(
            study.training,
            seeds=(0,),
            steps=2,
            batch_size=2,
            validation_interval=1,
        ),
        estimators=tuple(
            {
                "name": name,
                "estimator": "dis_jax",
                "config": {
                    "patch_size": 5,
                    "patch_stride": 4,
                    "grad_desc_iters": 1,
                    "levels": 1,
                    "start_level": 0,
                    "output_full_res": True,
                    "var_refine_iters": 0,
                    "use_temporal_propagation": False,
                },
            }
            for name in ("specialist0", "specialist1", "reference")
        ),
        splits={"train": (10,), "validation": (20,), "test": (30,)},
        teachers=("ideal_pair", "reference"),
    )
    root = tmp_path_factory.mktemp("quieting")
    run(study, root, "all")
    return study, root


def _consume(study: Study, root: Path, stage: str) -> None:
    """Exercise a campaign consumer without recollecting trajectories."""
    if stage == "rescore":
        rescore(
            study, {"rescore": {"tolerance": [0.08]}}, root, root / "rescored"
        )
    else:
        run(study, root, stage)


def test_complete_quieting_pipeline(completed_run: tuple[Study, Path]) -> None:
    """Real SynthPix, DIS and ART of PIV stages reuse completed results."""
    study, tmp_path = completed_run
    first = read_artifact(tmp_path, "results")
    second = run(study, tmp_path, "all")
    assert first == second, "Completed episodes and checkpoints must be reused"
    assert (
        first["methods"]["reference"]["cost_delta_pp"] == 0
    ), "Reference must be the paired comparison origin"
    assert (
        "art_of_piv" in first["methods"]
    ), "Export one ART of PIV interval row"
    data = read_trajectory(tmp_path / "evaluation/30-reference")
    np.testing.assert_allclose(
        data["rms"][1:, 0], data["rms"][:-1, -1], atol=1e-6
    )
    assert data["modal_estimates"].shape == (
        study.task.intervals,
        3,
        2,
    ), "Keep both feedback coefficients for every estimator and pair"
    np.testing.assert_allclose(
        data["observed"], data["modal_estimates"][:, 2], atol=1e-6
    )
    assert not list(
        tmp_path.glob("*.pdf")
    ), "Reports do not generate PDF figures"
    assert not (
        tmp_path / "numbers.tex"
    ).exists(), "Reports do not generate TeX"
    assert not (
        tmp_path / "evaluation/30-window_oracle"
    ).exists(), "The window oracle is evaluated in the sensitivity campaign"
    for episode in (tmp_path / "evaluation").iterdir():
        snapshots = [
            e
            for e in read_events(episode)
            if e.get("extra.name", "").startswith("snapshot/")
        ]
        assert bool(snapshots) == (
            episode.name == "30-art0"
        ), "Only the selected router retains spatial fields"
    assert not list(
        tmp_path.rglob("trajectory.npz")
    ), "Goggles events are the trajectory source"
    assert not list(
        tmp_path.rglob("history.json")
    ), "Training metrics have one source"
    history = read_history(tmp_path / "training/seed0")
    assert set(history[0]) == {
        "step",
        "loss",
        "mean_epe",
    }, "Retain only optimization and checkpoint-selection records"
    changed = replace(study, task=replace(study.task, coupling=0.1))
    with pytest.raises(ValueError, match="changed"):
        run(changed, tmp_path, "collect")


def test_checkpoint_resume(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """Resume preserves the optimizer and subsequent sampled batches."""
    study, root = completed_run
    identity = read_artifact(root, "run")["identity"]
    training, validation = (
        Dataset(study, root, split, identity)
        for split in ("train", "validation")
    )
    shortened = replace(study, training=replace(study.training, steps=1))
    for configuration in (shortened, study):
        with local_logging(
            tmp_path, "flowgames.experiments.quieting.training.seed0"
        ) as logger:
            train(
                configuration, training, validation, 0, tmp_path, logger=logger
            )
    expected = read_history(root / "training/seed0")
    actual = read_history(tmp_path)
    assert (
        actual == expected
    ), "Resumed losses and validation results must match"


def test_sensitivity_and_rescoring(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """Sensitivity runs and objective rescoring export paired comparisons."""
    study, root = completed_run
    suite = {
        "screen_seeds": [40],
        "screen": {},
        "max_divergence": 1e-4,
        "max_enstrophy_tail": 1.0,
        "rescore": {"tolerance": [0.08], "horizon": [0.02]},
    }
    cases = run_cases(study, suite, tmp_path, "screen")
    assert cases["nominal"]["status"] == "complete", "Run the declared cases"
    assert set(cases["nominal"]["methods"]) == {
        "reference",
        "whole_frame_oracle",
    }, "Screen only the comparison reported in the sensitivity tables"
    scores = rescore(study, suite, root, tmp_path / "rescored")
    assert len(scores) == 2, "Rescore without recollecting trajectories"
    expected_methods = {*BASELINES, *(f"art{s}" for s in study.training.seeds)}
    for result in scores.values():
        assert set(result) == expected_methods, "Rescore every evaluated router"
    art = read_trajectory(root / "evaluation/30-art0")
    reference = read_trajectory(root / "evaluation/30-reference")
    objective = replace(study.objective, tolerance=0.08)
    expected = [
        score(
            data["rms"],
            data["commands"],
            study.task.dt,
            np.asarray(study.controller.bounds),
            objective,
        )
        for data in (art, reference)
    ]
    assert scores["tolerance-0.08"]["art0"]["cost_delta_pp"] == pytest.approx(
        100 * (expected[0]["cost"] - expected[1]["cost"])
    ), "ART rescoring must use its own closed-loop trajectory"


@pytest.mark.parametrize("stage", ["report", "rescore", "train"])
@pytest.mark.parametrize("source", ["campaign", "seed", "method"])
def test_mixed_episode_rejected(
    completed_run: tuple[Study, Path],
    tmp_path: Path,
    stage: str,
    source: str,
) -> None:
    """Consumers reject intact episodes outside the expected campaign slot."""
    study, root = completed_run
    target = tmp_path / "target"
    shutil.copytree(root, target)
    parent = "data/train" if stage == "train" else "evaluation"
    seed = study.splits["train" if stage == "train" else "test"][0]
    destination = target / parent / f"{seed}-reference"
    shutil.rmtree(destination)
    if source == "campaign":
        changed = replace(study, task=replace(study.task, coupling=0.1))
        with local_logging(
            tmp_path / "foreign", "flowgames.experiments.quieting.metadata"
        ) as logger:
            identity = prepare_run(changed, tmp_path / "foreign", logger=logger)
        summary = run_episode(
            changed,
            "reference",
            seed,
            destination,
            identity,
            save_images=stage == "train",
        )
    else:
        sibling = (
            root / "data/validation/20-reference"
            if source == "seed"
            else root / parent / f"{seed}-ideal_pair"
        )
        shutil.copytree(sibling, destination)
        summary = read_artifact(destination, "summary")
    assert (
        completed(destination, summary["identity"]) == summary
    ), "The copied episode must be intact; campaign membership must reject it"
    with pytest.raises(ValueError, match=r"Episode.*mismatch"):
        _consume(study, target, stage)


@pytest.mark.parametrize("stage", ["report", "rescore"])
def test_evaluation_checkpoint_mismatch_rejected(
    completed_run: tuple[Study, Path], tmp_path: Path, stage: str
) -> None:
    """Evaluation consumers bind ART episodes to the selected checkpoint."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    training = tmp_path / "training/seed0"
    selected = read_artifact(training, "result")["best_step"]
    checkpoint = training / "checkpoints" / str(selected)
    (checkpoint / "extra-state").write_bytes(b"different checkpoint contents")
    with pytest.raises(ValueError, match=r"Episode.*mismatch"):
        _consume(study, tmp_path, stage)


@pytest.mark.parametrize(
    "field", ["run_identity", "seed", "method", "checkpoint"]
)
def test_inconsistent_episode_metadata_rejected(
    completed_run: tuple[Study, Path], tmp_path: Path, field: str
) -> None:
    """A valid content digest does not excuse contradictory episode metadata."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    episode = tmp_path / "evaluation/30-reference"
    summary = read_artifact(episode, "summary")
    if field == "seed":
        summary["episode"]["seed"] = 999
    else:
        summary[field] = "another-episode"
    (episode / "artifacts/summary_0.json").write_text(json.dumps(summary))
    assert (
        completed(episode, summary["identity"]) is not None
    ), "The event and media integrity checks must still pass"
    with pytest.raises(ValueError, match="Episode metadata mismatch"):
        run(study, tmp_path, "report")


@pytest.mark.parametrize("stage", ["report", "rescore", "train"])
def test_missing_campaign_episode_rejected(
    completed_run: tuple[Study, Path], tmp_path: Path, stage: str
) -> None:
    """Consumers require every declared episode before producing results."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    name = (
        "data/train/10-reference"
        if stage == "train"
        else "evaluation/30-reference"
    )
    shutil.rmtree(tmp_path / name)
    with pytest.raises(FileNotFoundError, match="Missing completed episode"):
        _consume(study, tmp_path, stage)


def test_corrupted_episode_rejected(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """A report cannot silently use an incomplete or corrupted trajectory."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    trajectory = tmp_path / "evaluation/30-reference/log.jsonl"
    trajectory.write_text(
        trajectory.read_text().replace('"rms": [', '"rms": [999,', 1)
    )
    with pytest.raises(ValueError, match="mismatch"):
        run(study, tmp_path, "report")


def test_original_cohort(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """Sensitivity baselines use separate seeds from ART test episodes."""
    study, _ = completed_run
    suite = {
        "original_seeds": [60],
        "max_divergence": 1e-4,
        "max_enstrophy_tail": 1.0,
        "rescore": {"tolerance": [0.08]},
    }
    results = run_cases(study, suite, tmp_path, "original")
    assert results["nominal"]["seeds"] == [
        60
    ], "Use the declared sensitivity seeds"
    assert (
        "window_oracle" in results["nominal"]["methods"]
    ), "Sensitivity baselines include the window oracle"
    data = read_trajectory(tmp_path / "original/nominal/60-uncontrolled")
    np.testing.assert_array_equal(data["commands"], 0)
    scores = rescore(
        study, suite, tmp_path / "original/nominal", tmp_path, original=True
    )
    assert set(scores["tolerance-0.08"]) == {
        "reference",
        "whole_frame_oracle",
    }, "The original cohort retains the paper's oracle/reference comparison"


def test_partial_collection_retry(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """A partial episode is replaced while verified siblings are reused."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    episode = tmp_path / "data/train/10-ideal_pair"
    (episode / "artifacts/summary_0.json").unlink()
    frame = episode / "images/frame_0.png"
    original = frame.read_bytes()
    frame.write_bytes(b"partial")
    (episode / "log.jsonl").write_text("interrupted manifest")
    run(study, tmp_path, "collect")
    assert frame.read_bytes() == original, "Recompute the same seeded pixels"
    events = [
        json.loads(row)
        for row in (episode / "log.jsonl").read_text().splitlines()
    ]
    assert (
        sum(e["kind"] == "metric" for e in events) == study.task.intervals
    ), "A retry must replace the manifest rather than append duplicate pairs"
    dataset = Dataset(
        study, tmp_path, "train", read_artifact(tmp_path, "run")["identity"]
    )
    assert len(dataset.errors) == study.task.intervals * len(
        study.teachers
    ), "The retried data is trainable"
