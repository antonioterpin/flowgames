"""Fixed image-derived particle mask; offline search against a slower DIS teacher."""
import argparse,json,time
import cv2,numpy as np,jax,jax.numpy as jnp
from common import OUT,SITE,CANDIDATES,make_dis,coarse,image_mask,save_json,preprocess,get_cache_dir,preprocessing_signature

NEW={}
for level,patch,stride in [(1,9,5),(1,13,5),(1,13,9),(1,17,9),(1,19,11),(0,9,7),(0,13,9),(0,17,13)]:
 for iters in (1,2):
  NEW[f'early_l{level}_p{patch}s{stride}i{iters}']=dict(patch_size=patch,patch_stride=stride,grad_desc_iters=iters,levels=1,start_level=level)
for patch,stride,iters in [(9,4,4),(11,4,4),(13,5,4),(13,5,2),(15,5,2),(17,5,4)]:
 NEW[f'broad_p{patch}s{stride}i{iters}']=dict(patch_size=patch,patch_stride=stride,grad_desc_iters=iters,levels=1,start_level=2)
for patch,stride in [(11,7),(11,9),(13,11),(15,13)]:
 for iters in (2,3,4):
  NEW[f'neighbor_p{patch}s{stride}i{iters}']=dict(patch_size=patch,patch_stride=stride,grad_desc_iters=iters,levels=1,start_level=1)
for patch,stride in [(7,7),(7,6),(9,9),(11,9)]:
 for iters in (2,4):
  NEW[f'native_p{patch}s{stride}i{iters}']=dict(patch_size=patch,patch_stride=stride,grad_desc_iters=iters,levels=1,start_level=0)
for patch,stride,iters in [(11,5,2),(11,5,3),(11,5,4),(11,5,6),(13,5,3),(15,5,2),(13,6,3),(13,6,4),(13,6,6),(13,8,4),(13,8,6),(9,5,4),(9,5,6)]:
 NEW[f'dense_p{patch}s{stride}i{iters}']=dict(patch_size=patch,patch_stride=stride,grad_desc_iters=iters,levels=1,start_level=1)
CANDIDATES.update(NEW)
p=argparse.ArgumentParser();p.add_argument('--input-blur',type=float,default=None);p.add_argument('--input-cap',type=float,default=None);p.add_argument('--pairs',type=int,default=6);p.add_argument('--captures',default='');p.add_argument('--candidates',default=','.join(['budget_p17s9i3','broad_15','budget_p19s11i3','local_13','coarse_13_i4']+list(NEW)));p.add_argument('--output',default='particle_screen');args=p.parse_args()
teacher=make_dis(CANDIDATES['coarse_13_i4']);inputs=[];captures={};cache_dir=get_cache_dir('particle_cache');cache_dir.mkdir(exist_ok=True)
for path in sorted((get_cache_dir('offline_cache')).glob(f'*_{args.pairs}.npz')):
 cap=path.stem.rsplit('_',1)[0]
 if args.captures and cap not in args.captures.split(','):continue
 d=np.load(path);meta=json.loads(str(d['meta']))
 assert meta['rpm'][3:]==[-200,200]
 captures[cap]=meta
 raw=np.load(OUT/'captures'/f'{cap}.npz')['frames'] if args.input_blur is not None or args.input_cap is not None else None
 for k,idx in enumerate(meta['indices']):
  a,b=d[f'{k}_a'],d[f'{k}_b'];ja,jb=jnp.asarray(a),jnp.asarray(b);cp=cache_dir/f'{cap}_{idx}.npz'
  if cp.exists():ref=np.load(cp)['flow']
  else:ref=np.asarray(teacher(ja,jb).block_until_ready());np.savez_compressed(cp,flow=ref)
  mask=image_mask(a,b);masks={'full':mask};refs={'full':ref}
  for size in (64,16):masks[str(size)]=cv2.resize(mask.astype('float32'),(size,size),interpolation=cv2.INTER_LINEAR)>.99;refs[str(size)]=coarse(ref,size)
  px,pt=d[f'{k}_px'],d[f'{k}_pt'];valid=cv2.remap(mask.astype('float32'),px[:,0].astype('float32')[:,None],px[:,1].astype('float32')[:,None],cv2.INTER_LINEAR)[:,0]>.99;px,pt=px[valid],pt[valid]
  if raw is not None:
   ca,cb=[preprocess(x,gaussian_sigma=args.input_blur,cap_n=args.input_cap) for x in raw[idx:idx+2]];ja,jb=jnp.asarray(ca),jnp.asarray(cb)
  inputs.append(dict(capture=cap,index=idx,ja=ja,jb=jb,shape=a.shape,refs=refs,masks=masks,px=px,pt=pt))
 print('PREP',cap,'rich16 counts',[int(x['masks']['16'].sum()) for x in inputs if x['capture']==cap],flush=True)
output=OUT/f'{args.output}.json';rows=[]
if output.exists():
 previous=json.loads(output.read_text())
 if previous.get('preprocessing_signature')!=preprocessing_signature():raise RuntimeError('Output belongs to another preprocessing epoch; use a fresh output name')
 rows=previous['rows']
completed={r['candidate'] for r in rows}
for name in args.candidates.split(','):
 if name in completed:continue
 print('COMPILE',name,flush=True);m=make_dis(CANDIDATES[name]);m(inputs[0]['ja'],inputs[0]['jb']).block_until_ready()
 for _ in range(5):m(inputs[0]['ja'],inputs[0]['jb']).block_until_ready()
 for item in inputs:
  durations=[]
  for _ in range(3):
   t=time.perf_counter();f=m(item['ja'],item['jb']);f.block_until_ready();durations.append((time.perf_counter()-t)*1000)
  f=np.asarray(f);row=dict(candidate=name,capture=item['capture'],index=item['index'],times_ms=durations,counts={s:int(mask.sum()) for s,mask in item['masks'].items()},tracked_particles=len(item['px']))
  for s in ['full','64','16']:
   pred=f if s=='full' else coarse(f,int(s));mask=item['masks'][s]
   row[f'epe_{s}']=float(np.linalg.norm(pred-item['refs'][s],axis=-1)[mask].mean()) if mask.any() else None
   up=pred if s=='full' else cv2.resize(pred,(item['shape'][1],item['shape'][0]),interpolation=cv2.INTER_LINEAR);px=item['px'];sampled=cv2.remap(up,px[:,0].astype('float32')[:,None],px[:,1].astype('float32')[:,None],cv2.INTER_LINEAR)[:,0]
   row[f'tracks_{s}']=float(np.linalg.norm(sampled-item['pt'],axis=-1).mean())
  rows.append(row)
 save_json(output,dict(preprocessing_signature=preprocessing_signature(),working_shape=list(inputs[0]['shape']),candidate_input_gaussian_sigma_override=args.input_blur,candidate_intensity_cap_override=args.input_cap,method='Only image-derived particle mask: GaussianBlur((a+b)/2, sigma=5)>12 on fixed preprocessed 0..255 images, excluding 24-pixel border. Identical mask for all candidates; coarse-grid mask uses bilinear interpolation >0.99. EPE candidate and teacher identically downsampled. Independent FB-filtered particle tracks also restricted to the mask. No full-interior accuracy scores.',teacher=dict(name='coarse_13_i4',**CANDIDATES['coarse_13_i4']),params={n:CANDIDATES[n] for n in args.candidates.split(',')},captures=captures,rows=rows,updated_unix=time.time()))
 print('DONE',name,'p95',round(float(np.percentile([t for r in rows if r['candidate']==name for t in r['times_ms']],95)),3),flush=True)
 del m;jax.clear_caches()
print('COMPLETE',flush=True)
