"""Prepare the fixed five-seed DIS augmentation ablation and its test data."""
import csv,json,shutil
from pathlib import Path
import yaml
from art_collection import SESSION,atomic_json
repo=SESSION.parent/'flowgym-pr70'
out=SESSION/'dis_augmentation_ablation';out.mkdir(exist_ok=True)
test=Path(json.loads((SESSION/'additional_test_session.json').read_text())['path'])
rows=list(csv.DictReader((SESSION/'dis/pairs.csv').open()))
for r in rows:
    for k in ('frame1','frame2'):r[k]=str((SESSION/'dis'/r[k]).relative_to(SESSION))
for record in ('dis_test01_opposingback','dis_test01_counter'):
    p=test/'dis/recordings'/record
    m=json.loads((p/'recording.json').read_text())
    assert m['split']=='test'
    for i in m['pair_indices']:
        rows.append(dict(frame1=str((p/'frames'/f'frame{i:06d}.png').relative_to(SESSION)),frame2=str((p/'frames'/f'frame{i+1:06d}.png').relative_to(SESSION)),label=m['label'],split='test'))
manifest=SESSION/'dis_ablation_pairs.csv'
assert not manifest.exists(),'Preserve the frozen ablation manifest'
with manifest.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['frame1','frame2','label','split']);w.writeheader();w.writerows(rows)
protocol=dict(seeds=list(range(5)),variants=['with_augmentation','without_augmentation'],steps=3000,batch_size=16,learning_rate=.001,
    library=str(repo/'experiments/pinball_dis_labels/library.yaml'),preprocessing=str(SESSION/'deployment_preprocessing.yaml'),
    image_shape=[720,768],manifest=str(manifest),test_session=str(test),counts={s:sum(r['split']==s for r in rows) for s in ('train','val','test')},
    checkpoint_selection='Lowest complete validation label error; earliest step breaks ties. Never select on test.',
    metric='Label classification error on every test pair exactly once; aggregate mean and population standard deviation across five seeds to match PR70 experiments/run.py.',
    paired_seeds=True,original_augmented_seed0_reused=True,original_augmented_seed0=str(SESSION/'dis/validation_results.json'),
    condition_note='Later acquisition block with unchanged camera, optics and laser configuration; no deliberate lighting or seeding perturbation.',
    source_commit='5550b78fc3cf9434b67bd54d7f530cf3bf7a7ab9')
atomic_json(out/'protocol.json',protocol)
print(json.dumps(protocol,indent=2))
