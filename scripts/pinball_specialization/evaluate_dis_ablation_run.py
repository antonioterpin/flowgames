"""Evaluate one validation-selected DIS checkpoint on val and untouched test recordings."""
import argparse,csv,hashlib,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import jax,jax.numpy as jnp,numpy as np,scipy.io,pyarrow as pa,pyarrow.parquet as pq
from flowgym.make import make_estimator
from flowgym.utils import load_configuration
S=Path('/home/antonioterpin/flowgames/results/pinball_specialization/art_training/session_20261025T2358Z')
R=S.parent/'flowgym-pr70';OUT=Path('/home/antonioterpin/paper-art-of-piv/data/fluidic_pinball/augmentation')
p=argparse.ArgumentParser();p.add_argument('--experiment',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--variant',required=True);p.add_argument('--output',type=Path,default=OUT);args=p.parse_args();OUT=args.output
exp=R/'experiments'/args.experiment
checkpoints=[]
for meta in exp.glob('runs/**/checkpoints/*/_CHECKPOINT_METADATA'):
    d=json.loads(meta.read_text()).get('metrics') or {}
    if not d and (meta.parent/'metrics/metrics').exists():d=json.loads((meta.parent/'metrics/metrics').read_text())
    if np.isfinite(d.get('mean_error',np.nan)):checkpoints.append((d['mean_error'],int(meta.parent.name),meta.parent))
error,step,checkpoint=min(checkpoints,key=lambda v:v[:2])
cfg=load_configuration(str(exp/'models/router.yaml'))
state,_,_,model=make_estimator(estimator_config=cfg,image_shape=(1,720,768),load_from=str(checkpoint),rng=jax.random.PRNGKey(0))
score=jax.jit(lambda a,b:model.q_estimate(a,b,state))
manifest=S/'dis_ablation_pairs.csv';allrows=list(csv.DictReader(manifest.open()))
rows=[(i,r) for i,r in enumerate(allrows) if r['split'] in ('val','test')]
root=S/'dis_augmentation_ablation/dataset';output=[];counts={}
def load(item):
    i,r=item;z=scipy.io.loadmat(root/r['split']/f"{i:06d}_{Path(r['frame1']).stem}.mat",variable_names=['I0','I1'])
    return z['I0'],z['I1']
with ThreadPoolExecutor(max_workers=8) as pool:
    for start in range(0,len(rows),16):
        batch=rows[start:start+16];images=list(pool.map(load,batch));a=np.stack([x[0] for x in images]);b=np.stack([x[1] for x in images]);n=len(batch)
        if n<16:a=np.pad(a,((0,16-n),(0,0),(0,0)));b=np.pad(b,((0,16-n),(0,0),(0,0)))
        logits=np.asarray(score(jnp.asarray(a),jnp.asarray(b)))[:n];assert np.isfinite(logits).all()
        probs=np.asarray(jax.nn.softmax(jnp.asarray(logits),axis=-1))
        for (i,r),pred,prob in zip(batch,np.argmax(logits,axis=-1),probs,strict=True):
            label=int(r['label']);pred=int(pred);split=r['split'];counts.setdefault(split,[0,0]);counts[split][0]+=int(pred==label);counts[split][1]+=1
            output.append(dict(variant=args.variant,seed=args.seed,split=split,csv_row=i,recording=Path(r['frame1']).parts[-3],frame1=r['frame1'],frame2=r['frame2'],label=label,prediction=pred,probability_a=float(prob[0]),probability_b=float(prob[1]),checkpoint_step=step))
        if start%640==0:print('SCORED',args.variant,args.seed,start+n,'/',len(rows),flush=True)
assert abs(error-(1-counts['val'][0]/counts['val'][1]))<=1/counts['val'][1]+1e-6
protocol=json.loads((S/'dis_augmentation_ablation/protocol.json').read_text())
metadata=dict(protocol=protocol,experiment=str(exp),checkpoint=str(checkpoint),checkpoint_step=step,validation_label_error=error,counts=counts,manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),scope='Classification of expert labels, not ground-truth velocity accuracy',completed_unix=time.time())
OUT.mkdir(parents=True,exist_ok=True)
table=pa.Table.from_pylist(output).replace_schema_metadata({b'provenance':json.dumps(metadata).encode()})
path=OUT/f'{args.variant}_seed{args.seed}.parquet';temp=path.with_suffix('.tmp');pq.write_table(table,temp,compression='zstd');temp.replace(path)
(S/'dis_augmentation_ablation'/f'{args.variant}_seed{args.seed}_results.json').write_text(json.dumps(metadata,indent=2)+'\n')
print(json.dumps(metadata),flush=True)
