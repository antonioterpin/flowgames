"""Export real acquisition and rectified views, with geometric ROI metadata."""
import json
import cv2
import numpy as np
import yaml
from common import OUT,SITE,save_json,preprocess

cfg=json.loads((OUT/'camera_config.json').read_text());hom=np.array(cfg['homography'])
step=yaml.safe_load((OUT/'preprocessing.yaml').read_text())['preprocessing_steps'][0]
h,w=step['target_height'],step['target_width'];ah,aw=cfg['image_height'],cfg['image_width']
x=int((aw-w)*step['fraction_h']);y=int((ah-h)*step['fraction_v'])
# Pixel boundary corners projected back to unrectified acquisition geometry.
corners=np.array([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]],np.float32)
projected=cv2.perspectiveTransform(corners,np.linalg.inv(hom))[0];projected[:,1]=ah-projected[:,1]
entries=[]
for path in sorted((OUT/'captures').glob('*.npz')):
 data=np.load(path);raw=data['frames'][0];rect=cv2.warpPerspective(raw,hom,(aw,ah))
 # Display-only common contrast gain. Estimator preprocessing is separate.
 vmax=max(1,float(np.percentile(raw,99.8)));gain=255/vmax
 for name,img in [('acquired',raw),('rectified',rect)]:
  enhanced=np.clip(img.astype(np.float32)*gain,0,255).astype(np.uint8)
  cv2.imwrite(str(SITE/f'roi_{path.stem}_{name}.jpg'),np.flipud(enhanced))
 cv2.imwrite(str(SITE/f'roi_{path.stem}_processed.jpg'),np.flipud(preprocess(raw)).astype(np.uint8))
 entries.append(dict(name=path.stem,label=('EXCLUDED · ' if path.stem.startswith(('low_inlet','validation_slow')) else '')+path.stem.replace('_',' ').title(),gain=gain))
save_json(SITE/'roi.json',dict(width=aw,height=ah,x=x,y=ah-y-h,crop_width=w,crop_height=h,native_x=x,native_y=y,
 projected_polygon=projected.tolist(),entries=entries,
 description='Red outline: identical 1024×640 working region for both DIS tunings. In rectified coordinates: x=3..1027, y=168..808. The lower channel-wall strip in the displayed view is removed before estimation. Both overview images are flipped vertically and contrast-enhanced for visibility; acquisition settings are unchanged.'))
print('ROI',x,y,w,h)
