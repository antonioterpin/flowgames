"""Shared live image publication for preview and recording; no motor control."""
import time,cv2,numpy as np,yaml
from common import OUT,SITE,preprocess,save_json

def write_jpg(name,image):
 path=SITE/name;tmp=path.with_name(path.stem+'.tmp.jpg');cv2.imwrite(str(tmp),image);tmp.replace(path)

def publish_live(raw,block,config,mode='preview'):
    now=time.time()
    H=np.array(config.homography);rect=cv2.warpPerspective(raw,H,(config.image_width,config.image_height));steps=yaml.safe_load((OUT/'preprocessing.yaml').read_text())['preprocessing_steps'];step=steps[0]
    h,w=step['target_height'],step['target_width'];ah,aw=raw.shape;x=int((aw-w)*step['fraction_h']);y=int((ah-h)*step['fraction_v']);corners=np.array([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]],np.float32);inv=np.linalg.inv(H);quad=cv2.perspectiveTransform(corners,inv)[0];quad[:,1]=ah-quad[:,1]
    gain=255/max(1,float(np.percentile(raw,99.8)))
    for name,img in [('live_acquired.jpg',raw),('live_rectified.jpg',rect)]:write_jpg(name,np.flipud(np.clip(img.astype('float32')*gain,0,255).astype('uint8')))
    current=preprocess(raw)
    write_jpg('live_processed.jpg',np.flipud(current).astype('uint8'))
    crop=rect[y:y+h,x:x+w].astype('float32')
    def stretch(z): return np.uint8(np.clip((z-z.min())/(z.max()-z.min()+1e-12)*255,0,255))
    write_jpg('live_crop_acquired.jpg',np.flipud(np.clip(crop*gain,0,255).astype('uint8')))
    active_cap=next(v['n'] for v in steps if v['name']=='intensity_capping');active_blur=next(v['sigma'] for v in steps if v['name']=='gaussian_blur')
    kernel=2*int(4*active_blur+.5)+1
    no_cap=stretch(cv2.GaussianBlur(crop,(kernel,kernel),active_blur,borderType=cv2.BORDER_REFLECT_101))
    no_blur=np.uint8(preprocess(raw,gaussian_sigma=0))
    gentle=np.minimum(crop,np.median(crop)+1.1*np.std(crop));gentle=stretch(cv2.GaussianBlur(gentle,(9,9),1,borderType=cv2.BORDER_REFLECT_101))
    for name,img in [('live_no_cap.jpg',no_cap),('live_no_blur.jpg',no_blur),('live_gentle.jpg',gentle)]:write_jpg(name,np.flipud(img))
    raw_path=OUT/'live_raw.npy';raw_tmp=OUT/'live_raw.tmp.npy';np.save(raw_tmp,raw);raw_tmp.replace(raw_path)
    cap_level=float(np.median(crop)+active_cap*np.std(crop))
    processing=dict(background_subtraction_threshold=0,raw_crop_percentiles=np.percentile(crop,[0,50,90,99,99.8,100]).tolist(),current_cap_level=cap_level,capped_pixel_fraction=float((crop>cap_level).mean()),current_blur_sigma=active_blur,current_cap_n=active_cap)
    save_json(SITE/'live_processing.json',dict(updated_unix=now,**processing))
    save_json(SITE/'live.json',dict(state='live',mode=mode,laser='enabled',updated_unix=now,block_id=block,width=aw,height=ah,crop=dict(x=x,y=ah-y-h,width=w,height=h,native_y=y),projected_polygon=quad.tolist(),inverse_homography=inv.tolist(),display_gain=gain,notice='Images vertically reflected and contrast-enhanced for display. Red is the actual current working crop; yellow is your browser-only proposal.'))
