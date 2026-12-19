"""Independent-pair flow estimation uses the core FlowGym setup."""

import jax.numpy as jnp
import numpy as np
import pytest

from flowgames.vision.estimators import make_flow_estimator, make_pair_estimator


@pytest.mark.parametrize("resize", ["none", "input", "crop", "output"])
def test_pair_estimator_geometry_and_independence(resize: str) -> None:
    """Preprocessing applies to both frames and calls carry no pair history."""
    config = {
        "estimator": "dis_jax",
        "config": {
            "patch_size": 5,
            "patch_stride": 2,
            "grad_desc_iters": 4,
            "levels": 2,
            "start_level": 0,
            "output_full_res": True,
            "var_refine_iters": 0,
            "use_temporal_propagation": False,
        },
    }
    shape = (32, 48)
    expected_shape = shape
    if resize == "crop":
        config["config"]["preprocess"] = [
            {"name": "crop_special", "target_height": 16, "target_width": 24}
        ]
        expected_shape = (16, 24)
    elif resize != "none":
        config["config"]["preprocess"] = [
            {"name": "resize_image", "target_height": 16, "target_width": 24}
        ]
        expected_shape = (16, 24)
    if resize == "output":
        config["config"]["postprocess"] = [
            {"name": "resize_flow", "target_height": 32, "target_width": 48}
        ]
        expected_shape = shape
    estimate = make_pair_estimator(config, shape)
    previous = jnp.asarray(
        np.random.default_rng(10).uniform(0, 255, shape), dtype=jnp.float32
    )
    current = jnp.roll(previous, 2, axis=1)
    flow = estimate(previous, current)
    assert flow.shape == (
        *expected_shape,
        2,
    ), "Configured output grid is respected"
    assert np.isfinite(
        flow
    ).all(), "A translated texture has finite displacement"
    assert (
        float(jnp.mean(flow[..., 0])) > 0.1
    ), "The x component detects rightward motion"
    # GPU reductions can differ by float32 roundoff even for repeated pairs.
    estimate(current, previous).block_until_ready()
    np.testing.assert_allclose(
        flow, estimate(previous, current), rtol=0, atol=2e-6
    )
    np.testing.assert_allclose(estimate(previous, previous), 0, atol=1e-5)
    with_choice = make_pair_estimator(config, shape, return_choice=True)
    selected_flow, choice = with_choice(previous, current)
    assert int(choice) == 0, "A fixed estimator has one library index"
    np.testing.assert_allclose(selected_flow, flow, atol=1e-5)


@pytest.mark.parametrize("load_from", [None, "/runs/art/checkpoints/120"])
def test_estimator_config_load_from_reaches_flowgym(
    monkeypatch: pytest.MonkeyPatch, load_from: str | None
) -> None:
    """A trained estimator's top-level ``load_from`` restores its weights."""
    seen: dict[str, object] = {}

    def fake_make_estimator(**kwargs: object) -> tuple[None, None, None, None]:
        seen.update(kwargs)
        return None, None, None, None

    monkeypatch.setattr(
        "flowgames.vision.estimators.make_estimator", fake_make_estimator
    )
    config: dict = {"estimator": "art_of_piv", "config": {}}
    if load_from is not None:
        config["load_from"] = load_from
    make_flow_estimator(config, (1, 32, 32))
    assert (
        seen["load_from"] == load_from
    ), "The checkpoint path must be handed to FlowGym's estimator factory"
