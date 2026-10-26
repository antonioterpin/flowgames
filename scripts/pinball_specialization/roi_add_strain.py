"""Add a physical deformation-rate view to existing recorded ROI fields."""
import json
import cv2,numpy as np
from matplotlib import colormaps
from common import SITE,OUT,preprocessing_signature,save_json
for kind in ['gpu_validation4','gpu_full_validation4','validation4','full_validation4']:
 p=SITE/f'roi_{kind}.json';r=json.loads(p.read_text())
 for record in r['records']:
  for ri in [1,2,3]:
   for ti in range(3):
    prefix=f"{record['base']}_R{ri}_{ti}";fields=np.load(SITE/f'{prefix}_fields.npz')
    for grid in ['full','64','16']:
     f=fields[grid];h=256/f.shape[0];du_dy,du_dx=np.gradient(f[...,0],h);dv_dy,dv_dx=np.gradient(f[...,1],h);strain=np.sqrt((du_dx-dv_dy)**2+(du_dy+dv_dx)**2)/.0025
     rgb=np.uint8(colormaps['magma'](np.clip(np.flipud(strain)/30,0,1))[...,:3]*255);rgb=cv2.resize(rgb,(512,512),interpolation=cv2.INTER_NEAREST);cv2.imwrite(str(SITE/f'{prefix}_{grid}_strain.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
 r['limits']['strain']=30.;save_json(p,r);save_json(OUT/'roi_study'/preprocessing_signature()/f'{kind}_render.json',r)
 print('STRAIN',kind,flush=True)
