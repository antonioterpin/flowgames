"""Verify every PR-70 cache label and the on-disk train/validation split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import scipy.io
from flowgym.flow.art_of_piv.estimator import ArtOfPIVEstimator

SESSION=Path(__file__).resolve().parents[2]/'results/pinball_specialization/art_training/session_20261025T2358Z'
REPO=SESSION.parent/'flowgym-pr70'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',choices=('dis','roi'),required=True);args=parser.parse_args()
    case=args.case;classes=2 if case=='dis' else 3
    with (SESSION/case/'pairs.csv').open() as f:rows=list(csv.DictReader(f))
    router=ArtOfPIVEstimator(router_config={'encoder':{'features_list':[1]},'head':{'hidden_dims':[1]}},
                            estimators_list_path=str(REPO/'experiments'/f'pinball_{case}_labels/library.yaml'),
                            image_shape=(1,64,64),require_cached_labels=True)
    router.preload_caches(str(SESSION/case/'dataset/cache'))
    assert len(router._unified_epe_index)==len(rows)
    shapes=set()
    for index,row in enumerate(rows):
        name=f"{index:06d}_{Path(row['frame1']).stem}.mat"
        file=SESSION/case/'dataset'/row['split']/name
        assert file.is_file()
        key=int(hashlib.md5(name.encode()).hexdigest()[:16],16)
        costs,mask=router._unified_epe_index[key]
        np.testing.assert_array_equal(costs,np.arange(classes)!=int(row['label']))
        assert mask.all()
        if index%500==0 or index==len(rows)-1:
            pair=scipy.io.loadmat(file)
            assert pair['I0'].shape==pair['I1'].shape==(720,768)
            assert pair['I0'].dtype==pair['I1'].dtype==np.float32
            assert np.isfinite(pair['I0']).all() and np.isfinite(pair['I1']).all()
            assert pair['I0'].min()>=0 and pair['I0'].max()<=255.001
            assert pair['V'].shape==(720,768,2) and not np.any(pair['V'])
            shapes.add(pair['I0'].shape)
    for split in ('train','val'):
        assert len(list((SESSION/case/'dataset'/split).glob('*.mat')))==sum(r['split']==split for r in rows)
    result=dict(case=case,pairs=len(rows),all_labels_verified=True,all_mat_paths_verified=True,
                sampled_mat_shapes=[list(s) for s in shapes],label_cost_semantics='0 selected, 1 otherwise; not velocity EPE')
    (SESSION/case/'dataset_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
