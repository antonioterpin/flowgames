"""Offline replay of the deployed ROI pipeline on saved validation frames."""
from pathlib import Path
import csv
import json
import time
import numpy as np
from PIL import Image
import jax
import jax.numpy as jnp
from flowgym.flow.postprocess import resize_flow
from experiments.drag_control.shared.node_configs import load_vision_config
from flowgames.vision.estimators import make_flow_estimator
from flowgames.vision.publisher import ImagePublisher
from select_art_flow import make_pair_estimator, SESSION

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/pinball_specialization/drag/roi_readiness'
OUT.mkdir(parents=True, exist_ok=True)
config = load_vision_config(estimator='pinball_roi_art', image_topic='vision.images', flow_topic='vision.flow')['ff_estimator_config']
trained, create, compute, model = make_flow_estimator(config, (1, 896, 1028))

def preprocess(image):
    for step in model.preprocessing_steps:
        image = step(image)
    return image

@jax.jit
def deployed(first, second, history):
    native, updated = ImagePublisher._compute_flow(first, second, history,
        compute_estimate_fn=compute, estimator_trained_state=trained,
        preprocess_fn=preprocess)
    field, _, _ = resize_flow(native[None], target_height=16, target_width=16)
    return native, field[0], updated

reference = make_pair_estimator('roi')
with (SESSION/'roi/pairs.csv').open() as f:
    rows = [r for r in csv.DictReader(f) if r['split']=='val']
by_label = {label:[r for r in rows if int(r['label'])==label] for label in range(3)}
# Alternate all three regions using three different image pairs from each.
selected = [by_label[label][index] for index in (100, 900, 1600) for label in range(3)]
results = []
history = None
for row in selected:
    first, second = [jnp.asarray(np.asarray(Image.open(SESSION/'roi'/row[key])), dtype=jnp.float32) for key in ('frame1','frame2')]
    assert first.shape == second.shape == (896,1028)
    if history is None:
        history = create(first[None], jax.random.PRNGKey(0))
    native, small, history = deployed(first,second,history)
    expected = reference(first,second)
    actual = np.asarray(native); target=np.asarray(expected['flow'])
    expected_small=np.asarray(resize_flow(expected['flow'][None],target_height=16,target_width=16)[0][0])
    choice=int(np.asarray(history['choices']).item())
    assert actual.shape==(256,256,2) and np.isfinite(actual).all()
    assert small.shape==(16,16,2) and np.isfinite(np.asarray(small)).all()
    assert history['images'].shape==(1,1,720,768)
    assert history['estimates'].shape==(1,1,256,256,2)
    assert choice==int(np.asarray(expected['choice']))==int(row['label'])
    # Nested JIT boundaries can change float32 DIS rounding. Bound errors
    # in physical pixel units, then independently check history invariance.
    delta = actual - target
    mean_epe = float(np.linalg.norm(delta,axis=-1).mean())
    assert float(np.abs(delta).max()) < 0.01
    assert mean_epe < 0.0001
    assert float(np.abs(np.asarray(small)-expected_small).max()) < 0.001
    fresh_history = create(first[None],jax.random.PRNGKey(0))
    fresh_native,fresh_small,_ = deployed(first,second,fresh_history)
    np.testing.assert_allclose(np.asarray(fresh_native),actual,atol=2e-5,rtol=1e-5)
    np.testing.assert_allclose(np.asarray(fresh_small),np.asarray(small),atol=2e-5,rtol=1e-5)
    record=dict(frame1=row['frame1'],frame2=row['frame2'],label=int(row['label']),choice=choice,
                native_max_abs_difference=float(np.abs(actual-target).max()),
                native_mean_reference_epe=mean_epe,history_invariant=True,
                fresh_history_max_abs_difference=float(np.abs(np.asarray(fresh_native)-actual).max()),
                published_max_abs_difference=float(np.abs(np.asarray(small)-expected_small).max()))
    results.append(record);print(record,flush=True)

# Warmed full native pipeline, published resize and device synchronization.
for _ in range(10):
    native,small,history=deployed(first,second,history);small.block_until_ready()
timings=[]
for _ in range(100):
    start=time.perf_counter_ns();native,small,history=deployed(first,second,history)
    np.asarray(small)
    timings.append((time.perf_counter_ns()-start)/1e6)
summary=dict(ready=True,case='regions',checkpoint=config['load_from'],gpu=str(jax.devices()),
    rows=results,observed_choices=sorted({r['choice'] for r in results}),native_shape=[256,256,2],
    published_shape=[16,16,2],router_input_shape=[720,768],
    pipeline_latency_ms=dict(median=float(np.median(timings)),p95=float(np.percentile(timings,95)),
    maximum=float(max(timings)),samples=len(timings),
    scope='Resident corrected image pairs; common preprocessing, ART selection, selected DIS,16x16 resize, CPU synchronization. Excludes camera acquisition, host upload, publication and controller.'),
    physical_run_started=False)
(OUT/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary['pipeline_latency_ms']),flush=True)
