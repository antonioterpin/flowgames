"""Export audited recording metadata and finished selector validation to Parquet."""
import json,hashlib
from pathlib import Path
import pyarrow as pa,pyarrow.parquet as pq
S=Path('/home/antonioterpin/flowgames/results/pinball_specialization/art_training/session_20261025T2358Z')
OUT=Path('/home/antonioterpin/paper-art-of-piv/data/fluidic_pinball');OUT.mkdir(parents=True,exist_ok=True)
T=Path(json.loads((S/'additional_test_session.json').read_text())['path'])
records=[]
for session in (S,T):
    for case in ('dis','roi'):
        for path in sorted((session/case/'recordings').glob('*/recording.json')):
            d=json.loads(path.read_text());rpm=d['cylinders_rpm']
            records.append(dict(session=session.name,case=case,recording=d['record_id'],split=d['split'],label=d['label'],pairs=d['pair_count'],frame_count=len(d['frames']),first_host_unix=d['first_host_unix'],last_host_unix=d['last_host_unix'],duration_seconds=d['duration_seconds'],settle_seconds=d['settle_seconds'],rpm3=rpm[0],rpm4=rpm[1],rpm5=rpm[2],propeller8=-200,propeller20=200,particle_support_fraction=d['particle_supported_fraction'],metadata_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
assert len(records)==25
pq.write_table(pa.Table.from_pylist(records).replace_schema_metadata({b'provenance':json.dumps(dict(training_session=str(S),test_session=str(T),sources='Audited per-recording recording.json artifacts; sensor and corrected PNGs retained in FlowGames',condition_note='No deliberate optical, camera, illumination or seeding change between the collection blocks')).encode()}),OUT/'recordings.parquet',compression='zstd')
r=json.loads((S/'dis/validation_results.json').read_text());preds=json.loads((S/'dis/validation_predictions.json').read_text())
for p in preds:p.update(case='dis',seed=r['seed'],checkpoint_step=r['checkpoint_step'])
pq.write_table(pa.Table.from_pylist(preds).replace_schema_metadata({b'provenance':json.dumps(r).encode()}),OUT/'dis_selector_validation.parquet',compression='zstd')
print('Exported',len(records),'recordings and',len(preds),'DIS validation predictions.')
