"""Small CPU runs of collection, training, checkpoint resume and evaluation."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.quieting.config import Study, load_study
from experiments.quieting.pipeline import run
from experiments.quieting.sensitivity import rescore, run_cases
from experiments.quieting.training import Dataset, train


@pytest.fixture(scope="module", autouse=True)
def campaign_runtime() -> None:
    """Require the documented opt-in FlowGym version for training tests."""
    pytest.importorskip(
        "flowgym.flow.art_of_piv.estimator",
        reason="Full campaign requires the pinned FlowGym runtime",
    )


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


def test_complete_quieting_pipeline(completed_run: tuple[Study, Path]) -> None:
    """Real SynthPix, DIS and ART of PIV stages reuse completed results."""
    study, tmp_path = completed_run
    first = json.loads((tmp_path / "results.json").read_text())
    second = run(study, tmp_path, "all")
    assert first == second, "Completed episodes and checkpoints must be reused"
    assert (
        first["methods"]["reference"]["cost_delta_pp"] == 0
    ), "Reference must be the paired comparison origin"
    assert (
        "art_of_piv" in first["methods"]
    ), "Export one ART of PIV interval row"
    with np.load(tmp_path / "evaluation/30-reference/trajectory.npz") as data:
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
    assert not list(tmp_path.glob("*.pdf")), "Plotting belongs to the paper"
    assert not (tmp_path / "numbers.tex").exists(), "Export TeX in the paper"
    assert not (
        tmp_path / "evaluation/30-window_oracle"
    ).exists(), (
        "The window oracle is reported only on the original appendix cohort"
    )
    for trajectory in (tmp_path / "evaluation").glob("*/trajectory.npz"):
        with np.load(trajectory) as data:
            assert ("images" in data) == (
                trajectory.parent.name == "30-art0"
            ), "Only the displayed ART of PIV trajectory needs spatial fields"
    history = json.loads((tmp_path / "training/seed0/history.json").read_text())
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
    training, validation = (
        Dataset(
            [
                root / "data" / split / f"{seed}-{method}"
                for method in study.teachers
            ]
        )
        for split, seed in (("train", 10), ("validation", 20))
    )
    shortened = replace(study, training=replace(study.training, steps=1))
    train(shortened, training, validation, 0, tmp_path)
    train(study, training, validation, 0, tmp_path)
    expected = json.loads((root / "training/seed0/history.json").read_text())
    actual = json.loads((tmp_path / "history.json").read_text())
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
    scores = rescore(study, suite, root, tmp_path / "rescored.json")
    assert len(scores) == 2, "Rescore without recollecting trajectories"


def test_corrupted_episode_rejected(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """A report cannot silently use an incomplete or corrupted trajectory."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    trajectory = tmp_path / "evaluation/30-reference/trajectory.npz"
    trajectory.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        run(study, tmp_path, "report")


def test_original_cohort(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """Keep the original sensitivity cohort separate from ART test episodes."""
    study, _ = completed_run
    suite = {
        "original_seeds": [60],
        "max_divergence": 1e-4,
        "max_enstrophy_tail": 1.0,
    }
    results = run_cases(study, suite, tmp_path, "original")
    assert results["nominal"]["seeds"] == [
        60
    ], "Use the declared original cohort"
    assert (
        "window_oracle" in results["nominal"]["methods"]
    ), "The appendix compares the local oracle on the original cohort"
    with np.load(
        tmp_path / "original/nominal/60-uncontrolled/trajectory.npz"
    ) as data:
        np.testing.assert_array_equal(data["commands"], 0)


def test_confirmation_cohort(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """Confirmation evaluates every declared baseline on separate seeds."""
    study, _ = completed_run
    suite = {
        "confirmation_seeds": [70],
        "max_divergence": 1e-4,
        "max_enstrophy_tail": 1.0,
    }
    result = run_cases(study, suite, tmp_path, "confirmation")["nominal"]
    assert (
        result["status"] == "complete"
    ), "Confirmation must finish and resolve"
    assert result["seeds"] == [70], "Keep confirmation separate from test data"
    assert set(result["methods"]) == {
        "ideal_pair",
        "specialist0",
        "specialist1",
        "reference",
        "whole_frame_oracle",
    }, "Confirmation evaluates all baseline feedback policies"


def test_partial_collection_retry(
    completed_run: tuple[Study, Path], tmp_path: Path
) -> None:
    """A partial episode is replaced while verified siblings are reused."""
    study, root = completed_run
    shutil.copytree(root, tmp_path, dirs_exist_ok=True)
    episode = tmp_path / "data/train/10-ideal_pair"
    (episode / "summary.json").unlink()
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
    dataset = Dataset([episode])
    assert (
        len(dataset.errors) == study.task.intervals
    ), "The retried data is trainable"
