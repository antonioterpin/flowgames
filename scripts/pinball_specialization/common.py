"""Reproducible replay helpers; no hardware is accessed by this module."""
import json
import time
from pathlib import Path
import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/pinball_specialization'
SITE = OUT / 'site'
cv2.setNumThreads(1)

# All are the same JAX DIS algorithm, with only permitted tuning parameters varied.
CANDIDATES = {
 'local_13_i6': dict(patch_size=13,patch_stride=5,grad_desc_iters=6,levels=1,start_level=1),
 'coarse_13_i4': dict(patch_size=13,patch_stride=5,grad_desc_iters=4,levels=3,start_level=1),
 'budget_p15s9i3': dict(patch_size=15,patch_stride=9,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p17s11i3': dict(patch_size=17,patch_stride=11,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p19s13i3': dict(patch_size=19,patch_stride=13,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p19s15i3': dict(patch_size=19,patch_stride=15,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p21s15i3': dict(patch_size=21,patch_stride=15,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p23s17i3': dict(patch_size=23,patch_stride=17,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p15s11i3': dict(patch_size=15,patch_stride=11,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p17s13i3': dict(patch_size=17,patch_stride=13,grad_desc_iters=3,levels=1,start_level=1),

 'budget_p11s7i3': dict(patch_size=11,patch_stride=7,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p11s7i6': dict(patch_size=11,patch_stride=7,grad_desc_iters=6,levels=1,start_level=1),
 'budget_p13s7i3': dict(patch_size=13,patch_stride=7,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p13s7i6': dict(patch_size=13,patch_stride=7,grad_desc_iters=6,levels=1,start_level=1),
 'budget_p15s7i3': dict(patch_size=15,patch_stride=7,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p15s7i6': dict(patch_size=15,patch_stride=7,grad_desc_iters=6,levels=1,start_level=1),
 'budget_p17s9i3': dict(patch_size=17,patch_stride=9,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p17s9i6': dict(patch_size=17,patch_stride=9,grad_desc_iters=6,levels=1,start_level=1),
 'budget_p19s11i3': dict(patch_size=19,patch_stride=11,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p19s11i6': dict(patch_size=19,patch_stride=11,grad_desc_iters=6,levels=1,start_level=1),
 'budget_p23s13i3': dict(patch_size=23,patch_stride=13,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p23s13i6': dict(patch_size=23,patch_stride=13,grad_desc_iters=6,levels=1,start_level=1),
 'budget_p27s15i3': dict(patch_size=27,patch_stride=15,grad_desc_iters=3,levels=1,start_level=1),
 'budget_p27s15i6': dict(patch_size=27,patch_stride=15,grad_desc_iters=6,levels=1,start_level=1),

 'local_19s9': dict(patch_size=19,patch_stride=9,grad_desc_iters=6,levels=1,start_level=1),
 'local_23s9': dict(patch_size=23,patch_stride=9,grad_desc_iters=6,levels=1,start_level=1),
 'local_25s11': dict(patch_size=25,patch_stride=11,grad_desc_iters=6,levels=1,start_level=1),
 'local_19i3': dict(patch_size=19,patch_stride=7,grad_desc_iters=3,levels=1,start_level=1),
 'local_23i3': dict(patch_size=23,patch_stride=9,grad_desc_iters=3,levels=1,start_level=1),
 'local_13': dict(patch_size=13,patch_stride=5,grad_desc_iters=4,levels=1,start_level=1),
 'local_15': dict(patch_size=15,patch_stride=5,grad_desc_iters=4,levels=1,start_level=1),
 'local_19s7': dict(patch_size=19,patch_stride=7,grad_desc_iters=6,levels=1,start_level=1),
 'broad_15': dict(patch_size=15,patch_stride=5,grad_desc_iters=4,levels=1,start_level=2),
 'broad_25': dict(patch_size=25,patch_stride=7,grad_desc_iters=6,levels=1,start_level=2),
 'fine_7_2L': dict(patch_size=7,patch_stride=5,grad_desc_iters=4,levels=2,start_level=0),
 'fine_9_s7': dict(patch_size=9,patch_stride=7,grad_desc_iters=6,levels=2,start_level=0),
 'small_coarse': dict(patch_size=7,patch_stride=4,grad_desc_iters=4,levels=2,start_level=1),
 'single_coarse': dict(patch_size=9,patch_stride=4,grad_desc_iters=4,levels=1,start_level=1),
 'single_coarse19': dict(patch_size=19,patch_stride=5,grad_desc_iters=6,levels=1,start_level=1),
 'single_broad': dict(patch_size=19,patch_stride=5,grad_desc_iters=6,levels=1,start_level=2),
 'paper_A': dict(patch_size=19,patch_stride=3,grad_desc_iters=16,levels=3,start_level=0),
 'paper_B': dict(patch_size=19,patch_stride=3,grad_desc_iters=4,levels=3,start_level=1),
 'fine_7': dict(patch_size=7,patch_stride=4,grad_desc_iters=4,levels=1,start_level=0),
 'fine_9': dict(patch_size=9,patch_stride=5,grad_desc_iters=6,levels=1,start_level=0),
 'fine_13': dict(patch_size=13,patch_stride=7,grad_desc_iters=8,levels=1,start_level=0),
 'mid_9': dict(patch_size=9,patch_stride=5,grad_desc_iters=4,levels=2,start_level=0),
 'mid_13': dict(patch_size=13,patch_stride=7,grad_desc_iters=6,levels=2,start_level=0),
 'coarse_9': dict(patch_size=9,patch_stride=4,grad_desc_iters=6,levels=3,start_level=1),
 'coarse_13': dict(patch_size=13,patch_stride=5,grad_desc_iters=6,levels=3,start_level=1),
 'coarse_19': dict(patch_size=19,patch_stride=6,grad_desc_iters=8,levels=3,start_level=1),
 'large_9': dict(patch_size=9,patch_stride=4,grad_desc_iters=8,levels=3,start_level=2),
 'large_13': dict(patch_size=13,patch_stride=5,grad_desc_iters=8,levels=3,start_level=2),
}

def save_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)



def preprocessing_signature():
    import hashlib
    payload=dict(camera=json.loads((OUT/'camera_config.json').read_text()),preprocessing=yaml.safe_load((OUT/'preprocessing.yaml').read_text()),implementation='explicit-opencv-v2')
    return hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()[:16]


def get_cache_dir(name):
    base=OUT/name;base.mkdir(exist_ok=True)
    marker=base/'preprocessing_signature.txt';tag=preprocessing_signature()
    if not marker.exists():marker.write_text(tag)
    path=base if marker.read_text().strip()==tag else base/tag
    path.mkdir(exist_ok=True)
    return path


def preprocess(raw, gaussian_sigma=None, cap_n=None):
    """Apply the exact supplied geometry/intensity steps, with no image resizing.

    Installed FlowGym lacks gaussian_blur and stretch_contrast(scale), so use
    explicit equivalent NumPy/OpenCV operators; preserve float32 0..255 scale.
    Gaussian border is reflect101, 9-pixel kernel (sigma=1, truncate=4).
    """
    config=json.loads((OUT/'camera_config.json').read_text())
    H=np.asarray(config['homography'])
    image=cv2.warpPerspective(raw,H,(config['image_width'],config['image_height']))
    steps=yaml.safe_load((OUT/'preprocessing.yaml').read_text())['preprocessing_steps']
    image=image.astype(np.float32)
    for step in steps:
        name=step['name']
        if name=='crop_special':
            h,w=image.shape; th,tw=step['target_height'],step['target_width']
            y=int((h-th)*step['fraction_v']);x=int((w-tw)*step['fraction_h'])
            image=image[y:y+th,x:x+tw].copy()
        elif name=='intensity_capping':
            n=step['n'] if cap_n is None else cap_n
            image=np.minimum(image,np.median(image)+n*np.std(image))
        elif name=='background_suppression':
            image=np.maximum(image-step['threshold'],0)
        elif name=='gaussian_blur':
            sigma=step['sigma'] if gaussian_sigma is None else gaussian_sigma
            if sigma==0: continue
            k=2*int(4*sigma+.5)+1
            image=cv2.GaussianBlur(image,(k,k),sigma,borderType=cv2.BORDER_REFLECT_101)
        elif name=='stretch_contrast':
            image=(image-image.min())/(image.max()-image.min()+1e-22)*step.get('scale',1)
        else: raise ValueError(name)
    return np.ascontiguousarray(image,dtype=np.float32)


def make_dis(params):
    import jax
    import jax.numpy as jnp
    from flowgym.flow.dis.process import estimate_dis_flow
    @jax.jit
    def run(a,b):
        return estimate_dis_flow(a[None],b[None],**params,level_steps=1,
            output_full_res=True,starting_flow=jnp.zeros((*a.shape,2),jnp.float32)[None],
            var_refine_iters=0)[0]
    return run


def coarse(flow,n,method='bilinear'):
    # Control observations preserve displacement in source-image pixels.
    return cv2.resize(flow,(n,n),interpolation=cv2.INTER_LINEAR if method=='bilinear' else cv2.INTER_AREA)


def residual(a,b,flow,mask):
    h,w=a.shape
    y,x=np.mgrid[:h,:w].astype(np.float32)
    qx=x+flow[...,0];qy=y+flow[...,1]
    warped=cv2.remap(b,qx,qy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    valid=mask&(qx>=8)&(qx<w-8)&(qy>=8)&(qy<h-8)
    aa=a[valid]; bb=warped[valid]
    if len(aa)<100: return {'nrmse':None,'ncc':None}
    aa=aa-aa.mean();bb=bb-bb.mean()
    ncc=np.dot(aa,bb)/(np.linalg.norm(aa)*np.linalg.norm(bb)+1e-12)
    nrmse=np.sqrt(np.mean((aa-bb)**2))/(np.std(aa)+1e-12)
    return {'nrmse':float(nrmse),'ncc':float(ncc)}


def image_mask(a,b):
    # Fixed within pair and independent of candidate: remove borders and dark solids.
    from shared_diagnostics import particle_support_mask
    return particle_support_mask(a,b,threshold=12.,sigma=5.,border=24)>.99


def short_pair_indices(data):
    """Infer illumination phase independently of the candidates.

    Frame BlockID parity can change relative to laser phase after a missed
    trigger. Compare both phases using fixed OpenCV DIS over initial adjacent
    pairs. The short 2.5 ms phase must have both better warping and smaller
    motion than the alternating ~30.8 ms phase. Frame-start timing alone cannot
    identify laser exposure separation.
    """
    frames=data['frames'];ids=data['block_ids'];samples={0:[],1:[]}
    checker=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    processed=[preprocess(x) for x in frames[:7]]
    for i in range(6):
        a,b=processed[i:i+2]
        f=checker.calc(np.uint8(a),np.uint8(b),None);m=image_mask(a,b)
        samples[int(ids[i]%2)].append((residual(a,b,f,m)['ncc'],float(np.median(np.linalg.norm(f,axis=-1)[m]))))
    stats={k:np.mean(v,axis=0) for k,v in samples.items()}
    phase=max(stats,key=lambda k:stats[k][0]);other=1-phase
    if stats[phase][0]<stats[other][0]+.03 or stats[phase][1]>stats[other][1]:
        raise RuntimeError(f'Cannot confidently identify short illumination phase: {stats}')
    return np.where((ids[:-1]%2==phase)&(np.diff(ids)==1))[0],dict(short_start_block_parity=phase,phase_stats={str(k):dict(ncc=float(v[0]),median_displacement=float(v[1])) for k,v in stats.items()})
