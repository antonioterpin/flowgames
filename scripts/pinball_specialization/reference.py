"""Independent normalized window-correlation diagnostic (not ground truth)."""
import numpy as np
import cv2


def reference(a,b,grid=16,patch=48,search=20):
    """Fixed windows; return subpixel translation and NCC peak confidence.

    Uses independent template matching instead of DIS optimization. Local flow
    deformation and sparse particles remain limitations. Bidirectional checking
    and a separated-peak margin filter reject ambiguous windows.
    """
    h,w=a.shape
    coords=[];flows=[];quality=[]
    def match(src,dst,x,y):
        half=patch//2
        template=src[y-half:y+half,x-half:x+half]
        roi=dst[y-half-search:y+half+search,x-half-search:x+half+search]
        if template.shape!=(patch,patch) or roi.shape!=(patch+2*search,patch+2*search):return None
        if np.std(template)<8:return None
        score=cv2.matchTemplate(roi,template,cv2.TM_CCOEFF_NORMED)
        _,v,_,loc=cv2.minMaxLoc(score);px,py=loc
        if px==0 or py==0 or px==2*search or py==2*search:return None
        copy=score.copy();copy[max(0,py-3):py+4,max(0,px-3):px+4]=-1
        margin=v-float(copy.max())
        dx=.5*(score[py,px-1]-score[py,px+1])/(score[py,px-1]-2*score[py,px]+score[py,px+1]+1e-12)
        dy=.5*(score[py-1,px]-score[py+1,px])/(score[py-1,px]-2*score[py,px]+score[py+1,px]+1e-12)
        return np.array([px+dx-search,py+dy-search]),v,margin
    for gy in range(grid):
        for gx in range(grid):
            x=int((gx+.5)*w/grid);y=int((gy+.5)*h/grid)
            if y<100 or x<patch//2+search or x>w-patch//2-search or y>h-patch//2-search:continue
            forward=match(a,b,x,y);back=match(b,a,x,y)
            if forward is None or back is None:continue
            f,v,margin=forward;rev,v2,margin2=back
            if min(v,v2)<.65 or min(margin,margin2)<.08 or np.linalg.norm(f+rev)>.8:continue
            coords.append((x,y));flows.append(f);quality.append((v,margin,np.linalg.norm(f+rev)))
    return np.array(coords),np.array(flows),np.array(quality)


def particle_tracks(a,b):
    """Independent sparse pyramidal-LK tracks with forward/backward rejection."""
    au=np.uint8(np.clip(a,0,255));bu=np.uint8(np.clip(b,0,255))
    mask=np.zeros_like(au);mask[30:-30,30:-30]=255
    points=cv2.goodFeaturesToTrack(au,maxCorners=1200,qualityLevel=.015,minDistance=9,mask=mask,blockSize=5)
    if points is None:return np.zeros((0,2)),np.zeros((0,2))
    opts=dict(winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001))
    nxt,status,err=cv2.calcOpticalFlowPyrLK(au,bu,points,None,**opts)
    back,status_back,_=cv2.calcOpticalFlowPyrLK(bu,au,nxt,None,**opts)
    p=points[:,0];q=nxt[:,0]
    valid=(status[:,0]>0)&(status_back[:,0]>0)&(np.linalg.norm(back[:,0]-p,axis=1)<.35)&(err[:,0]<15)
    valid&=(q[:,0]>20)&(q[:,0]<a.shape[1]-20)&(q[:,1]>20)&(q[:,1]<a.shape[0]-20)
    return p[valid],q[valid]-p[valid]
