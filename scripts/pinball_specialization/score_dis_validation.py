"""Score frozen DIS choices on all held-out pairs; save auditable Parquet shards."""
import csv,hashlib,json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import cv2,jax.numpy as jnp,numpy as np,scipy.io,pyarrow as pa,pyarrow.parquet as pq
from common import ROOT,SITE,image_mask,make_dis,coarse
from shared_diagnostics import flow_pair_diagnostics,PROVENANCE
from art_collection import atomic_json
S=ROOT/'results/pinball_specialization/art_training/session_20261025T2358Z'
OUT=Path('/home/antonioterpin/paper-art-of-piv/data/fluidic_pinball/self_supervised_validation');OUT.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(1)
frozen=json.loads((S/'frozen_experiment.json').read_text())
params={k:v['params'] for k,v in frozen['relative_pair'].items()}
params['Fixed']=dict(start_level=0,levels=2,patch_size=19,patch_stride=13,grad_desc_iters=2)
models={k:make_dis(v) for k,v in params.items()}
manifest=S/'dis/pairs.csv';allrows=list(csv.DictReader(manifest.open()));rows=[(i,r) for i,r in enumerate(allrows) if r['split']=='val']
protocol=dict(split='val',pair_count=len(rows),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
    parameters=params,reference=dict(implementation='OpenCV DIS',opencv=cv2.__version__,preset='medium',finest_scale=0,patch_size=12,patch_stride=3,gradient_iterations=64,variational_iterations=20,mean_normalization=True,spatial_propagation=True),
    support='Candidate-independent particle support on native parent images: Gaussian sigma5 only for mask construction, mean intensity threshold12, border24; no blur in estimator input.',
    scales=['native','64','16'],units='Source-image displacement pixels per image pair',
    resampling='OpenCV bilinear resizing to64x64/16x16, preserving source-pixel vector magnitudes. Reconstruct on native locations for fixed-support comparison.',
    correlation='Mean local zero-mean normalized cross-correlation after flow warping, 15x15 native-pixel windows. One validity intersection for all candidates/scales within a pair.',
    error='Mean Euclidean discrepancy with R12; both fields undergo the same resampling. Evaluated on fixed native particle support. R12 is not ground truth.',
    diagnostics_provenance=PROVENANCE,scope='Descriptive means over full validation recordings, not IID confidence intervals or independent test results.')
(S/'dis/self_supervised_protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
completed=set()
for p in OUT.glob('part_*.parquet'):
    t=pq.read_table(p,columns=['csv_row']);completed.update(t.column('csv_row').to_pylist())
rows=[r for r in rows if r[0] not in completed];pending={};buffer=[];part=len(list(OUT.glob('part_*.parquet')));done=len(completed);started=time.time()
def load(item):
    i,r=item;z=scipy.io.loadmat(S/'dis/dataset/val'/f"{i:06d}_{Path(r['frame1']).stem}.mat",variable_names=['I0','I1']);return z['I0'],z['I1']
def evaluate(item,a,b,fields):
    i,row=item;mask=image_mask(a,b);assert mask.sum()>100
    ref=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    ref.setFinestScale(0);ref.setPatchSize(12);ref.setPatchStride(3);ref.setGradientDescentIterations(64);ref.setVariationalRefinementIterations(20);ref.setUseMeanNormalization(True);ref.setUseSpatialPropagation(True)
    r12=ref.calc(np.uint8(a),np.uint8(b),None);fields.update(R12=r12,Zero=np.zeros_like(r12))
    correlations={};errors={};valid=mask.copy();h,w=a.shape
    for scale in ('native','64','16'):
        target=r12 if scale=='native' else coarse(r12,int(scale))
        for name,f in fields.items():
            f=f if scale=='native' else coarse(f,int(scale))
            delta=f-target
            if scale!='native':delta=cv2.resize(delta,(w,h));f=cv2.resize(f,(w,h))
            errors[(name,scale)]=float(np.linalg.norm(delta,axis=-1)[mask].mean())
            result=flow_pair_diagnostics(a,b,f,window_size=15)
            correlations[(name,scale)]=result['correlation'];valid &= result['valid']
    assert valid.sum()>100
    return [dict(csv_row=i,recording=Path(row['frame1']).parts[1],label=int(row['label']),model=name,scale=scale,
                 reference_epe_px=errors[(name,scale)],warped_local_ncc=float(corr[valid].mean()),particle_support_pixels=int(mask.sum()),correlation_support_pixels=int(valid.sum()))
            for (name,scale),corr in correlations.items()]
def flush():
    global part,buffer
    if not buffer:return
    t=pa.Table.from_pylist(buffer).replace_schema_metadata({b'provenance':json.dumps(protocol).encode()})
    p=OUT/f'part_{part:05d}.parquet';tmp=p.with_suffix('.tmp');pq.write_table(t,tmp,compression='zstd');tmp.replace(p);part+=1;buffer=[]
def consume(f):
    global done
    buffer.extend(f.result());done+=1
    if done%32==0:
        flush();atomic_json(SITE/'art-dis-self-supervised.json',dict(state='scoring',completed=done,total=protocol['pair_count'],updated_unix=time.time()));print('SCORED',done,'/',protocol['pair_count'],'elapsed',round(time.time()-started),flush=True)
with ThreadPoolExecutor(max_workers=12) as workers:
    for item in rows:
        a,b=load(item);ja,jb=jnp.asarray(a),jnp.asarray(b)
        fields={n:np.asarray(model(ja,jb).block_until_ready()) for n,model in models.items()}
        pending[workers.submit(evaluate,item,a,b,fields)]=item[0]
        if len(pending)>=24:
            finished,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in finished:consume(f);del pending[f]
    while pending:
        finished,_=wait(pending,return_when=FIRST_COMPLETED)
        for f in finished:consume(f);del pending[f]
flush();atomic_json(SITE/'art-dis-self-supervised.json',dict(state='complete',completed=done,total=protocol['pair_count'],updated_unix=time.time(),protocol=protocol));print('SELF-SUPERVISED SCORING COMPLETE',done,flush=True)
