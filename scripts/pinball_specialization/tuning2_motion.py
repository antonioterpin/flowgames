"""Magnify actual particle pairs and plot predicted endpoints, without a quality score."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from common import OUT,SITE,get_cache_dir,image_mask,save_json
p=argparse.ArgumentParser();p.add_argument('--report',default='tuning2');p.add_argument('--convergence-check',action='store_true');p.add_argument('--output',default='tuning2_motion');args=p.parse_args()
report=json.loads((SITE/f'{args.report}.json').read_text());size=96;zoom=6;examples=[]
colors={'A':(250,178,82),'B':(91,235,153),'C':(121,180,255),'R':(220,165,250),'D':(245,235,140),'A6':(255,133,93)}
if args.convergence_check:
 import jax.numpy as jnp
 from common import make_dis
 check_params=dict(report['params'][report['selected']['A']],grad_desc_iters=6)
 check_model=make_dis(check_params)
def particles(a,mask):
 count,labels,stats,centroids=cv2.connectedComponentsWithStats(np.uint8((a>100)&mask),8)
 pts=[]
 for n in range(1,count):
  x,y,w,h,area=stats[n]
  if not 2<=area<=80 or max(w,h)>15:continue
  ys,xs=np.where(labels[y:y+h,x:x+w]==n);weights=a[y+ys,x+xs];pts.append((float(np.average(x+xs,weights=weights)),float(np.average(y+ys,weights=weights)),float(weights.sum())))
 return sorted(pts,key=lambda t:t[2],reverse=True)
for regime in report['regimes']:
 cap=regime['name'];d=np.load(get_cache_dir('offline_cache')/f'{cap}_32.npz');meta=json.loads(str(d['meta']));candidates=[]
 for i,pair in enumerate(regime['pairs']):
  k=meta['indices'].index(pair['index']);a,b=d[f'{k}_a'],d[f'{k}_b'];mask=image_mask(a,b);fields=np.load(SITE/f"{regime['base']}_fields_{i}.npz");fa,fb=fields['A_full'],fields['B_full'];delta=np.linalg.norm(fa-fb,axis=-1);points=particles(a,mask);h,w=a.shape
  for y in range(24,h-size-24,32):
   for x in range(24,w-size-24,32):
    pts=[pt for pt in points if x+8<pt[0]<x+size-8 and y+8<pt[1]<y+size-8]
    m=mask[y:y+size,x:x+size]
    if len(pts)<8 or m.mean()<.2:continue
    score=float(np.mean(delta[y:y+size,x:x+size][m]));candidates.append((score,i,k,x,y,pts))
 if not candidates:continue
 best=max(candidates,key=lambda t:t[0]);central=min(candidates,key=lambda t:(t[1]!=len(regime['pairs'])//2,(t[3]+size/2-report['working_shape'][1]/2)**2+(t[4]+size/2-report['working_shape'][0]/2)**2))
 for which,choice in [('disagreement',best),('central',central)]:
  score,i,k,x0,y0,points=choice;pair=regime['pairs'][i];a,b=d[f'{k}_a'],d[f'{k}_b'];fields=np.load(SITE/f"{regime['base']}_fields_{i}.npz");a0=np.flipud(a[y0:y0+size,x0:x0+size]);b0=np.flipud(b[y0:y0+size,x0:x0+size]);prefix=f"tuning2_motion_{report['signature']}_{cap}_{which}";selected=[]
  for pt in points:
   if all(np.hypot(pt[0]-q[0],pt[1]-q[1])>12 for q in selected):selected.append(pt)
   if len(selected)>=8:break
  def write(name,rgb):
   rgb=cv2.resize(np.uint8(np.clip(rgb,0,255)),(size*zoom,size*zoom),interpolation=cv2.INTER_NEAREST);cv2.imwrite(str(SITE/f'{prefix}_{name}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR));return rgb
  write('first',np.repeat(a0[...,None],3,axis=-1));write('second',np.repeat(b0[...,None],3,axis=-1));write('overlay',np.stack([b0,a0,np.maximum(a0,b0)],axis=-1))
  endpoints={};points_array=np.array([[pt[0],pt[1]] for pt in selected],np.float32)
  prediction_fields={label:fields[f'{label}_full'] for label in [*report['selected'],'R']}
  if args.convergence_check:prediction_fields['A6']=np.asarray(check_model(jnp.asarray(a),jnp.asarray(b)).block_until_ready())
  for label,f in prediction_fields.items():
   disp=cv2.remap(f,points_array[:,0,None],points_array[:,1,None],cv2.INTER_LINEAR)[:,0];endpoints[label]=disp.tolist();rgb=cv2.resize(np.repeat(np.uint8(b0)[...,None],3,axis=-1),(size*zoom,size*zoom),interpolation=cv2.INTER_NEAREST)
   for number,((x,y,_),(u,v)) in enumerate(zip(selected,disp),1):
    start=(int((x-x0+.5)*zoom),int((size-.5-(y-y0))*zoom));end=(int((x+u-x0+.5)*zoom),int((size-.5-(y+v-y0))*zoom))
    cv2.drawMarker(rgb,start,(180,180,180),cv2.MARKER_CROSS,7,1);cv2.arrowedLine(rgb,start,end,colors[label],1,cv2.LINE_AA,tipLength=.2);cv2.circle(rgb,end,4,colors[label],1,cv2.LINE_AA);cv2.putText(rgb,str(number),(start[0]+5,start[1]-5),cv2.FONT_HERSHEY_SIMPLEX,.35,(220,220,220),1,cv2.LINE_AA)
   cv2.imwrite(str(SITE/f'{prefix}_{label}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
  overview=np.repeat(np.uint8(np.flipud(a))[...,None],3,axis=-1);cv2.rectangle(overview,(x0,a.shape[0]-y0-size),(x0+size,a.shape[0]-y0),(255,80,50),2);cv2.imwrite(str(SITE/f'{prefix}_context.jpg'),cv2.cvtColor(overview,cv2.COLOR_RGB2BGR))
  examples.append(dict(regime=cap,label=regime['label'],selection=which,selection_note='Largest mean A/B disagreement among 96-pixel windows containing at least eight bright components; deliberately selected to inspect disagreement, not representative accuracy.' if which=='disagreement' else 'Particle-rich window nearest the center of the middle displayed pair; independent of A/B disagreement.',prefix=prefix,pair_index=pair['index'],time_s=pair['time_s'],crop_native=[x0,y0,size,size],zoom=zoom,source_points=[[x-x0,y-y0] for x,y,_ in selected],predicted_displacements=endpoints,illumination_interval_ms=2.5))
result=dict(signature=report['signature'],input_shape=report['working_shape'],selected=report['selected'],convergence_check=check_params if args.convergence_check else None,note='Both images use identical no-blur intensity-capped preprocessing. Cyan shows frame 1, magenta frame 2, white their overlap. Predictions are native flow sampled at first-frame bright-component centroids. Grey crosses are source locations; colored rings are predicted locations in frame 2. Arrow lengths are true displacements, enlarged with the image; no vector normalization. Centroids are image features, not verified particle correspondences.',examples=examples)
save_json(SITE/f'{args.output}.json',result);save_json(OUT/f'{args.output}.json',result);print('PARTICLE VIEWS',len(examples),flush=True)
