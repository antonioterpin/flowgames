"""Show the fixed scored mask and describe particle-feature coverage."""
import argparse,json,cv2,numpy as np
from common import OUT,SITE,image_mask,save_json,get_cache_dir,preprocessing_signature
p=argparse.ArgumentParser();p.add_argument('--captures',default='fixed_return_positive,fixed_counter3_counter,initial_positive,high_counter300');p.add_argument('--pairs',type=int,default=6);p.add_argument('--output',default='particle_coverage');args=p.parse_args()
rows=[]
for cap in args.captures.split(','):
 path=get_cache_dir('offline_cache')/f'{cap}_{args.pairs}.npz';d=np.load(path);stats=[]
 for k in range(args.pairs):
  a,b=d[f'{k}_a'],d[f'{k}_b'];mask=image_mask(a,b);h,w=a.shape
  points=cv2.goodFeaturesToTrack(np.uint8(a),maxCorners=10000,qualityLevel=.02,minDistance=5,blockSize=5)
  xy=points[:,0];counts=np.zeros((h//32,w//32),dtype=int)
  for x,y in xy:counts[min(int(y)//32,counts.shape[0]-1),min(int(x)//32,counts.shape[1]-1)]+=1
  interior=counts[1:-1,1:-1];s=dict(features=len(xy),rich_fraction=float(mask[24:-24,24:-24].mean()),rich_grid_16=int((cv2.resize(mask.astype('float32'),(16,16),interpolation=cv2.INTER_LINEAR)>.99).sum()),rich_grid_64=int((cv2.resize(mask.astype('float32'),(64,64),interpolation=cv2.INTER_LINEAR)>.99).sum()),tiles_below3_fraction=float((interior<3).mean()),tiles_below5_fraction=float((interior<5).mean()),median_features_per_32_tile=float(np.median(interior)),left_features_per_tile=float(counts[1:-1,1:w//64].mean()),right_features_per_tile=float(counts[1:-1,w//64:-1].mean()));stats.append(s)
  if k==0:
   gray=np.uint8(np.clip(a*1.5,0,255));rgb=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB);rgb[mask]=np.maximum(rgb[mask],np.array([35,125,75],dtype='uint8'));rgb=np.flipud(rgb).copy();small=np.flipud(cv2.resize(mask.astype('float32'),(16,16),interpolation=cv2.INTER_LINEAR)>.99)
   for gy in range(16):
    for gx in range(16):cv2.circle(rgb,(int((gx+.5)*w/16),int((gy+.5)*h/16)),4,(100,255,170) if small[gy,gx] else (95,95,95),-1)
   cv2.imwrite(str(SITE/f'particle_mask_{cap}.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
 rows.append(dict(capture=cap,summary={key:float(np.mean([s[key] for s in stats])) for key in stats[0]},pairs=stats))
result=dict(note='Feature detections are an image-evidence proxy, not a calibrated particle count. Same goodFeaturesToTrack settings on all frames. 32px tile statistics exclude one border tile. Green overlay is the actual scoring mask; bright green dots are valid 16x16 sample centers.',rows=rows)
save_json(OUT/f'{args.output}.json',result);save_json(SITE/f'{args.output}.json',result)
print(json.dumps(result,indent=2))
