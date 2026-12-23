"""North-up ground-plane camera. Points in the tracker are at half resolution."""
import numpy as np
import cv2 as cv
from lattice import project

def translate(base,delta):
    T=base.copy()
    T[:,2]+=base[:,:2]@delta
    return T

def zoom(base,scale,center):
    x,y=center
    return np.array([[scale,0,x*(1-scale)],[0,scale,y*(1-scale)],[0,0,1.]])@base

def fit_motion(base,a,b,shape,tolerance=1.8,locked=False):
    """Fit horizontal camera travel in tile space, then test optical zoom.

    Under perspective the same northward camera pan induces different
    horizontal displacements near opposite corners. A screen similarity
    cannot model those displacements without accumulating scale errors.
    """
    if len(a)<6:return
    h,w=shape[:2]
    mid=np.array([w,h],float)
    inv=np.linalg.inv(base)
    ground=project(inv,2*a).astype(float)
    target=b.astype(float)*2
    delta=np.median(project(inv,target)-ground,axis=0)
    if not np.isfinite(delta).all():return
    def solve(d,z,allow_zoom):
        for _ in range(4):
            world=ground+d
            den=world@base[2,:2]+base[2,2]
            if np.min(np.abs(den))<1e-6:return
            uv=(world@base[:2,:2].T+base[:2,2])/den[:,None]
            residual=target-(mid+(uv-mid)*z)
            dist=np.linalg.norm(residual,axis=1)
            cutoff=max(2*tolerance,2.8*np.median(dist))
            good=dist<cutoff
            if good.sum()<6:return
            J=z*(base[:2,:2]-uv[:,:,None]*base[2,:2])/den[:,None,None]
            if allow_zoom:J=np.concatenate((J,(uv-mid)[:,:,None]),axis=2)
            update=np.linalg.lstsq(J[good].reshape(-1,J.shape[-1]),residual[good].ravel(),rcond=None)[0]
            d=d+update[:2]
            if allow_zoom:z+=update[2]
            if np.linalg.norm(update)<1e-5:break
        pose=zoom(translate(base,d),z,mid)
        errors=np.linalg.norm(project(pose,ground)-target,axis=1)*.5
        return pose,errors,z
    fixed=solve(delta,1.,False)
    if fixed is None:return
    best=fixed
    if not locked and np.median(fixed[1])>.08:
        flexible=solve(delta,1.,True)
        if flexible is not None and .78<flexible[2]<1.27:
            # A measurable change must explain residuals across the frame.
            if abs(flexible[2]-1)>.00065 and np.median(flexible[1])+.035<.83*np.median(fixed[1]):
                best=flexible
    M,errors,z=best
    ok=errors<tolerance
    if not np.isfinite(M).all() or ok.sum()<6:return
    return M,ok,z

def spread(pts,shape):
    return cv.contourArea(cv.convexHull(np.ascontiguousarray(pts,np.float32)))/np.prod(shape[:2])

