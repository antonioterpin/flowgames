"""Materialize the frozen pinball libraries and PR-70 training recipe."""
from pathlib import Path
import copy
import json
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/pinball_specialization'
SESSION = OUT / 'art_training/session_20261025T2358Z'
REPO = OUT / 'art_training/flowgym-pr70'
freeze = json.loads((SESSION / 'frozen_experiment.json').read_text())
steps = yaml.safe_load((SESSION / 'frozen_preprocessing.yaml').read_text())['preprocessing_steps']
# sigma=0 and threshold=0 are identities; omit the unsupported sigma=0 step.
steps = [s for s in steps if not (s['name'] == 'gaussian_blur' and s['sigma'] == 0)]
assert not any(s['name'] == 'gaussian_blur' for s in steps)
common = dict(jit=True, preset=1, level_steps=1, output_full_res=True,
              sequential_batch=True, start_level=0, use_mean_normalization=False,
              use_spatial_propagation=False, use_temporal_propagation=False,
              var_refine_iters=0, preprocess=[], postprocess=[])

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False))

write(SESSION / 'deployment_preprocessing.yaml', {'preprocessing_steps': steps})
for case in ('dis', 'roi'):
    exp = REPO / 'experiments' / f'pinball_{case}_labels'
    names = []
    params = ([freeze['relative_pair'][name]['params'] for name in ('A', 'B')]
              if case == 'dis' else [{k: freeze['roi_model'][k] for k in ('patch_size', 'patch_stride', 'grad_desc_iters', 'levels', 'start_level')}]*3)
    for index, p in enumerate(params):
        config = copy.deepcopy(common)
        config.update(p)
        if case == 'roi':
            r = freeze['roi_regions'][index]
            fv, fh = r['y']/(720-256), r['x']/(768-256)
            assert int((720-256)*fv) == r['y'] and int((768-256)*fh) == r['x']
            config['preprocess'] = [dict(name='crop_special', target_height=256, target_width=256, fraction_v=fv, fraction_h=fh)]
        path = exp / 'members' / f'{index}.yaml'
        write(path, {'estimator': 'dis_jax', 'estimate_type': 'flow', 'config': config})
        names.append(str(path))
    library = exp / 'library.yaml'
    write(library, {'cache_id_base': f'pinball-{case}-expert-labels', 'estimators': names})
    model = yaml.safe_load((REPO / 'experiments/real_labels/models/router.yaml').read_text())
    model['config']['estimators_list_path'] = str(library)
    model['study']['name'] = exp.name
    model['study']['tags'].update({'session': SESSION.name, 'case': case, 'seed': 0})
    write(exp / 'models/router.yaml', model)
    train = yaml.safe_load((REPO / 'experiments/real_labels/datasets/train.yaml').read_text())
    val = yaml.safe_load((REPO / 'experiments/real_labels/datasets/val.yaml').read_text())
    for data, split in ((train,'train'),(val,'val')):
        data['image_shape'] = [720,768]
        data['file_list'] = [str(SESSION / case / 'dataset' / split)]
        data['worker_count'] = 8
    val['loop'] = False
    train['caching']['root_dir'] = str(SESSION / case / 'dataset/cache')
    train['validation']['dataset'] = str(exp / 'datasets/val.yaml')
    # Grain pads each worker's tail separately. Exhaust the non-looping
    # sampler instead of stopping at ceil(total_pairs / batch_size).
    train['validation']['num_batches'] = 10000
    write(exp / 'datasets/train.yaml', train)
    write(exp / 'datasets/val.yaml', val)
    run = yaml.safe_load((REPO / 'experiments/real_labels/exp.yaml').read_text())
    run['dataset'] = str(exp / 'datasets/train.yaml')
    write(exp / 'exp.yaml', run)
    deploy = copy.deepcopy(model)
    deploy['config']['preprocess'] = steps
    deploy['config']['require_cached_labels'] = False
    # load_from is filled only once the best checkpoint exists.
    write(SESSION / case / 'deployment_template.yaml', deploy)
    print(case, library)
