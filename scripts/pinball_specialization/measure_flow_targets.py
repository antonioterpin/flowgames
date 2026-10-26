"""Offline target discovery on existing recordings; never accesses hardware.

Use the frozen DIS members and common fixed comparators on every sampled pair.
Reduce native estimates with the deployed FlowGym antialiased resize, preserving
source-image displacement units. Samples are uniform in time, not quality-picked.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.io import loadmat

from common import ROOT, make_dis, image_mask
from flowgym.flow.postprocess import resize_flow

SESSION = ROOT / 'results/pinball_specialization/art_training/session_20261025T2358Z'
OUTPUT = ROOT / 'results/pinball_specialization/flow_targets_20261026'


def properties(flow):
    """Simple physical summaries of the same whole 16x16 measurement window."""
    u, v = flow[..., 0], flow[..., 1]
    speed = np.hypot(u, v)
    centered = flow - flow.mean((0, 1))
    # Differences are in source pixels / pair; derivatives use source-pixel spacing.
    vort = np.gradient(v, 768 / 16, axis=1) - np.gradient(u, 720 / 16, axis=0)
    return dict(
        mean_u=float(u.mean()), mean_v=float(v.mean()),
        mean_speed=float(speed.mean()), rms_speed=float(np.sqrt((speed**2).mean())),
        spatial_rms=float(np.sqrt((centered**2).sum(-1).mean())),
        left_minus_right_u=float(u[:, :8].mean() - u[:, 8:].mean()),
        left_minus_right_v=float(v[:, :8].mean() - v[:, 8:].mean()),
        top_minus_bottom_u=float(u[:8].mean() - u[8:].mean()),
        top_minus_bottom_v=float(v[:8].mean() - v[8:].mean()),
        mean_vorticity=float(vort.mean()), rms_vorticity=float(np.sqrt((vort**2).mean())),
        interior_mean_u=float(u[1:-1, 1:-1].mean()),
        interior_mean_v=float(v[1:-1, 1:-1].mean()),
        interior_mean_speed=float(speed[1:-1, 1:-1].mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples-per-recording', type=int, default=60)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    frozen = json.loads((SESSION / 'frozen_experiment.json').read_text())
    parameters = {k: v['params'] for k, v in frozen['relative_pair'].items()}
    parameters['Fixed'] = frozen['fixed_comparator']['params']
    reduce = jax.jit(lambda f: resize_flow(f[None], 16, 16)[0][0])
    models = {}
    for name, parameters_ in parameters.items():
        full = make_dis(parameters_)
        models[name] = jax.jit(lambda a, b, full=full: reduce(full(a, b)))

    manifest = SESSION / 'dis/pairs.csv'
    groups = defaultdict(list)
    with manifest.open() as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            groups[Path(row['frame1']).parts[1]].append((i, row))
    items = []
    for recording, rows in sorted(groups.items()):
        meta = json.loads((SESSION / 'dis/recordings' / recording / 'recording.json').read_text())
        for ordinal in np.unique(np.linspace(0, len(rows)-1, args.samples_per_recording).round().astype(int)):
            i, row = rows[ordinal]
            items.append(dict(csv_row=i, recording=recording, split=row['split'],
                              label=int(row['label']), regime=meta['regime'],
                              rpm3=meta['cylinders_rpm'][0], rpm4=meta['cylinders_rpm'][1], rpm5=meta['cylinders_rpm'][2],
                              pair_ordinal=int(ordinal), nominal_elapsed_s=float(ordinal/30),
                              frame1=row['frame1'], frame2=row['frame2']))
    source_hash = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    protocol = dict(
        source_session=str(SESSION), source_manifest_sha256=source_hash(manifest),
        preprocessing_sha256=source_hash(SESSION / 'deployment_preprocessing.yaml'),
        samples_per_recording=args.samples_per_recording, pair_count=len(items),
        selection='Uniform rounded linspace over each complete recording, including endpoints; no quality or prediction filter.',
        parameters=parameters, reference=dict(name='R12', implementation='OpenCV DIS',
            finest_scale=0, patch_size=12, patch_stride=3, gradient_iterations=64,
            variational_iterations=20, mean_normalization=True, spatial_propagation=True),
        resampling='Deployed FlowGym resize_flow: JAX bilinear, antialias=True; no vector magnitude rescaling.',
        units='Source-image displacement pixels per short-pulse image pair. Vorticity: inverse pairs. No SI velocity calibration assumed.',
        axes='Native corrected camera coordinates: u right, v down; crop x=255,y=156,width=768,height=720.',
        support='Image-derived particle support, independent of model; stored as fractional cell coverage. All simple summaries use the same full crop.',
        uncertainty='Temporal quantiles and between-recording variation; samples are not independent replicates.',
        proposed_target=dict(waveform='square', endpoint_interval_s=15, period_s=30),
        versions=dict(jax=jax.__version__, opencv=cv2.__version__),
        devices=[str(d) for d in jax.devices()], script_sha256=source_hash(Path(__file__)),
    )
    (OUTPUT / 'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')

    def reference(a, b):
        ref = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        ref.setFinestScale(0)
        ref.setPatchSize(12)
        ref.setPatchStride(3)
        ref.setGradientDescentIterations(64)
        ref.setVariationalRefinementIterations(20)
        ref.setUseMeanNormalization(True)
        ref.setUseSpatialPropagation(True)
        native = ref.calc(a.astype(np.uint8), b.astype(np.uint8), None)
        mask = image_mask(a, b).astype(np.float32)
        return native, cv2.resize(mask, (16, 16), interpolation=cv2.INTER_AREA)

    rows = []
    pending = []
    start = time.monotonic()
    def consume(item, fields, future):
        native, support = future.result()
        fields['R12'] = np.asarray(reduce(jnp.asarray(native)).block_until_ready())
        assert all(np.isfinite(f).all() and f.shape == (16, 16, 2) for f in fields.values())
        for name, flow in fields.items():
            rows.append(dict(**item, model=name, u=flow[...,0].ravel().tolist(),
                             v=flow[...,1].ravel().tolist(), support=support.ravel().tolist(),
                             particle_support_fraction=float(support.mean()), **properties(flow)))
        if len(rows) % 80 == 0:
            table = pa.Table.from_pylist(rows).replace_schema_metadata({b'provenance': json.dumps(protocol).encode()})
            tmp = OUTPUT / 'fields.tmp.parquet'
            pq.write_table(table, tmp, compression='zstd')
            tmp.replace(OUTPUT / 'fields.parquet')
            print(f"MEASURED {len(rows)//4}/{len(items)} pairs in {time.monotonic()-start:.1f}s", flush=True)

    with ThreadPoolExecutor(max_workers=2) as workers:
        for item in items:
            path = SESSION / 'dis/dataset' / item['split'] / f"{item['csv_row']:06d}_{Path(item['frame1']).stem}.mat"
            images = loadmat(path, variable_names=['I0','I1'])
            a, b = images['I0'].astype(np.float32), images['I1'].astype(np.float32)
            assert a.shape == b.shape == (720, 768)
            future = workers.submit(reference, a, b)
            ja, jb = jnp.asarray(a), jnp.asarray(b)
            fields = {name: np.asarray(model(ja, jb).block_until_ready()) for name, model in models.items()}
            pending.append((item, fields, future))
            if len(pending) >= 4:
                consume(*pending.pop(0))
        for item in pending:
            consume(*item)
    table = pa.Table.from_pylist(rows).replace_schema_metadata({b'provenance': json.dumps(protocol).encode()})
    pq.write_table(table, OUTPUT / 'fields.parquet', compression='zstd')
    print('COMPLETE', len(rows), 'rows', round(time.monotonic()-start, 1), 'seconds', flush=True)


if __name__ == '__main__':
    main()
