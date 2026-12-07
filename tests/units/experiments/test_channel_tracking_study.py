"""Selection, split, deployment, and feedback behavior for channel tracking."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from experiments.channel_tracking.config import Controller
from experiments.channel_tracking.controller import PI
from experiments.channel_tracking.iterative_study import (
    deployment_directory,
    greedy_reselect,
)
from experiments.channel_tracking.released_model import configuration
from experiments.channel_tracking.repeated_tracking import (
    compare_validation,
    review_update,
    split_pairs,
)
from experiments.channel_tracking.storage import write_json
from experiments.channel_tracking.study import Study
from experiments.channel_tracking.training import (
    transfer_router_params,
    validate_split,
)


def test_saturation_does_not_wind_up_and_can_unwind():
    """Saturated commands cannot accumulate an outward integral error."""
    controller = PI(Controller(kp=2, ki=1, max_acceleration=1), 0.1, [0, 0])
    for _ in range(50):
        np.testing.assert_allclose(controller.command([2, -2]), [-1, 1])
    np.testing.assert_allclose(controller.integral, 0)
    np.testing.assert_allclose(controller.command([0.1, -0.1]), [-0.21, 0.21])
    controller.integral[:] = [2, -2]
    controller.command([0.01, -0.01])
    assert np.all(
        np.abs(controller.integral) < 2
    ), "Opposing error must unwind an integral even before desaturation"
    with pytest.raises(ValueError, match="finite velocity error"):
        controller.command([np.nan, 0])


def test_split_keeps_exposures_disjoint():
    """Validation blocks and temporal margins prevent shared exposures."""
    indices = split_pairs(800, 0.05, 4, period=10, duration=2, gap=0.2)

    def frames(pairs):
        return {i + d for i in pairs for d in (0, 1)}

    train = frames(indices["train"])
    validation = frames(indices["validation"])
    assert (
        not train & validation
    ), "Training and validation may not share an exposure"
    phase = np.remainder(np.array(indices["validation"]) * 0.05, 10)
    assert np.all(
        phase >= 8 - 1e-10
    ), "Only the last two seconds are validation"
    validate_split(
        SimpleNamespace(frame_ids=train),
        SimpleNamespace(frame_ids=validation),
        unit="frames",
    )
    with pytest.raises(ValueError, match="frames must be disjoint"):
        validate_split(
            SimpleNamespace(frame_ids=train),
            SimpleNamespace(frame_ids=train),
            unit="frames",
        )


def test_greedy_reselection_keeps_complements_without_duplicates():
    """A bounded library adds complementary estimators until gain stops."""
    errors = np.array([[1, 5, 4, 1], [5, 1, 4, 5], [5, 5, 1, 5]])
    chosen = greedy_reselect(errors, ["a", "b", "c", "duplicate"], 10)
    assert set(chosen) == {
        "a",
        "b",
        "c",
    }, "A zero-gain duplicate must not enter the library"
    assert (
        len(greedy_reselect(errors, ["a", "b", "c", "duplicate"], 2)) == 2
    ), "The library cap must be respected"


def validation_rows(old, new):
    """Use different batch sizes so acceptance must weight by pair count."""
    return [
        dict(
            branch="art",
            iteration=step,
            dataset=name,
            pairs=count,
            relative_aepe=value,
        )
        for step, values in [(0, old), (1, new)]
        for name, count, value in zip(["a", "b"], [1, 9], values, strict=True)
    ]


def test_review_weights_validation_and_retains_incumbent(tmp_path):
    """A worsening update retains the preceding deployable library."""
    rows = validation_rows([1, 1], [0, 2])
    comparison = compare_validation(rows, 1)
    assert not comparison[
        "accepted"
    ], "A lower unweighted batch mean is insufficient"
    assert comparison["candidate_relative_aepe"] == pytest.approx(
        1.8
    ), "Acceptance must weight pairs rather than batches"
    write_json(tmp_path / "models/art/0/selected.json", {"selector": None})
    write_json(
        tmp_path / "models/art/1/selected.json", {"selector": "candidate"}
    )
    write_json(tmp_path / "audits/1.json", rows)
    review_update(tmp_path, 1)
    assert (
        deployment_directory(tmp_path, "models/art/1")
        == tmp_path / "models/art/0"
    ), "Rejected proposals must resolve to the retained estimator"
    assert compare_validation(validation_rows([1, 1], [0.5, 0.5]), 1)[
        "accepted"
    ], "A strict improvement must be accepted"
    assert not compare_validation(validation_rows([1, 1], [1, 1]), 1)[
        "accepted"
    ], "Ties must retain the deployed model"
    rows[-1]["pairs"] = 8
    with pytest.raises(ValueError, match="identical validation pairs"):
        compare_validation(rows, 1)


def test_seed_reservations_survive_resume_and_share_ledger(tmp_path):
    """Independent jobs reserve distinct consecutive episode seeds."""

    def study(folder, namespace):
        folder.mkdir()
        write_json(
            folder / "protocol.json",
            dict(
                rollout_seed_policy="unique_sequential",
                rollout_seed_registry=str(tmp_path / "seeds.json"),
                rollout_seed_namespace=namespace,
            ),
        )
        (folder / "environment.yaml").write_text("{}")
        return Study(folder)

    first, second = study(tmp_path / "first", "first"), study(
        tmp_path / "second", "second"
    )
    assert first.rollout_seeds("batch", [0, 0]) == [
        0,
        1,
    ], "Initial reservation must be consecutive"
    assert second.rollout_seeds("batch", [0]) == [
        2
    ], "The shared registry must prevent cross-study seed reuse"
    assert first.rollout_seeds("batch", [0, 0]) == [
        0,
        1,
    ], "Resuming a batch must preserve its episode identities"
    with pytest.raises(ValueError, match="cannot change its rollout count"):
        first.rollout_seeds("batch", [0])


def test_checkpoint_resolution_uses_deployed_library(tmp_path):
    """Released checkpoints resolve retained updates and relative paths."""
    folder = tmp_path / "art/repetition-0/update-2"
    folder.mkdir(parents=True)
    (folder / "estimator.yaml").write_text(
        yaml.safe_dump(
            dict(
                estimator="art_of_piv",
                load_from="checkpoint",
                config=dict(estimators_list_path="estimators.yaml"),
            )
        )
    )
    write_json(
        tmp_path / "deployments.json",
        [
            dict(
                method="art",
                repetition=0,
                update=5,
                deployed=str(folder.relative_to(tmp_path)),
            )
        ],
    )
    config = configuration(tmp_path)
    assert (
        Path(config["load_from"]) == folder / "checkpoint"
    ), "The retained checkpoint must be loaded"
    assert (
        Path(config["config"]["estimators_list_path"])
        == folder / "estimators.yaml"
    ), "Library order must come from the same deployment"
    with pytest.raises(ValueError, match="one released"):
        configuration(tmp_path, repetition=1)


def test_warm_start_matches_heads_by_estimator_identity():
    """Reordered libraries transfer matching heads and retain new heads."""
    before = {
        "encoder": np.ones(2),
        "head_0": np.array([3.0]),
        "head_1": np.array([4.0]),
    }
    new = {
        "encoder": np.zeros(2),
        "head_0": np.array([0.0]),
        "head_1": np.array([0.0]),
    }
    transferred = transfer_router_params(new, before, ["b", "c"], ["a", "b"])
    np.testing.assert_array_equal(transferred["encoder"], before["encoder"])
    np.testing.assert_array_equal(transferred["head_0"], before["head_1"])
    np.testing.assert_array_equal(transferred["head_1"], new["head_1"])
