"""Same GPU DIS in each fixed region; screen structural preservation without hardware."""
import argparse,json,time
import cv2,numpy as np,jax.numpy as jnp
from common import OUT,get_cache_dir,preprocessing_signature,CANDIDATES,make_dis,image_mask,coarse,save_json
p=argparse.ArgumentParser();p.add_argument('--captures',default='roi_validation1_positive,roi_validation1_counter,roi_validation1_reverse');p.add_argument('--models',default='mid_13,coarse_13_i4,paper_A');p.add_argument('--output',default='gpu_screen_v2.json');p.add_argument('--same-support',action='store_true');args=p.parse_args()
sig=preprocessing_signature();study=OUT/'roi_study'/sig;sel=json.loads((study/'frozen_selection_v2_before_validation.json').read_text());rois=[s['region'] for s in sel['selected']];data={c:np.load(get_cache_dir('offline_cache')/f'{c}_32.npz') for c in args.captures.split(',')};rows=[]
def variation(f,mask):
 h,w=f.shape[:2];yy,xx=np.mgrid[:h,:w];X=np.column_stack([np.ones(h*w),(xx.ravel()+.5)*256/w-128,(yy.ravel()+.5)*256/h-128]);v=mask.ravel();coef=np.linalg.lstsq(X[v],f.reshape(-1,2)[v],rcond=None)[0];J=coef[1:].T;return float(256/np.sqrt(12)*np.linalg.norm(J-np.eye(2)*np.trace(J)/2))
for name in args.models.split(','):
 model=make_dis(CANDIDATES[name]);cache=get_cache_dir('roi_gpu_cache')/name;cache.mkdir(exist_ok=True);warm=False
 for cap,d in data.items():
  meta=json.loads(str(d['meta']));frames=[]
  for k in np.linspace(0,31,8,dtype=int):
   idx=meta['indices'][k];a,b=d[f'{k}_a'],d[f'{k}_b'];regions=[]
   for ri,r in enumerate(rois):
    x,y=r['x'],r['y'];aa=a[y:y+256,x:x+256].copy();bb=b[y:y+256,x:x+256].copy();mask=image_mask(aa,bb);cp=cache/f'{cap}_{idx}_roi{ri+1}_x{x}y{y}.npz'
    if cp.exists():v=np.load(cp);f=v['flow'];ms=float(v['ms'])
    else:
     ja,jb=jnp.asarray(aa),jnp.asarray(bb);ja.block_until_ready();jb.block_until_ready()
     if not warm:
      for _ in range(5):model(ja,jb).block_until_ready()
      warm=True
     tick=time.perf_counter();v=model(ja,jb);v.block_until_ready();ms=(time.perf_counter()-tick)*1000;f=np.asarray(v);np.savez_compressed(cp,flow=f,ms=ms)
    stats={}
    for size in ['full','64','16']:
     g=f if size=='full' else coarse(f,int(size));valid=mask if size=='full' else cv2.resize(mask.astype('float32'),(int(size),int(size)))>.99;stats[size]=variation(g if size=='full' else cv2.resize(g,(256,256)),mask) if args.same_support else variation(g,valid)
    regions.append(dict(ms=ms,variation=stats))
   frames.append(regions)
  summaries={size:[float(np.median([frame[ri]['variation'][size] for frame in frames])) for ri in range(3)] for size in ['full','64','16']}
  row=dict(model=name,capture=cap,summary=summaries,frames=frames,same_support=args.same_support);rows.append(row);save_json(study/args.output,dict(signature=sig,selection=sel,rows=rows));print(name,cap,{g:[round(x,3) for x in v] for g,v in summaries.items()},flush=True)
