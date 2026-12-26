"""Fit screen-space tile corners, independently of the cached shore."""
import cv2 as cv
import numpy as np

def project(M,pts):
    return cv.perspectiveTransform(np.float32(pts).reshape(1,-1,2),M)[0]

def corners(img,step,threshold=.84):
    # White diamonds mark whole tiles. Thinner crosses midway are half tiles.
    g=cv.cvtColor(img,cv.COLOR_BGR2GRAY)
    factor=67/step
    if not .35<factor<3:return np.empty((0,2))
    if factor>1.65:factor=1.65
    g=cv.resize(g,None,fx=factor,fy=factor,interpolation=cv.INTER_LINEAR)
    y,x=np.mgrid[-11:12,-11:12]
    t=np.maximum(np.clip(2-np.minimum(abs(x),abs(y))*.9,0,1)*.78,np.clip((8-abs(x)-abs(y))/2,0,1))
    r=cv.matchTemplate(g,np.uint8(t*255),cv.TM_CCOEFF_NORMED)
    y,x=np.where((r==cv.dilate(r,np.ones((13,13),np.uint8)))&(r>threshold))
    if len(x)>250:return np.empty((0,2))
    return (np.column_stack([x,y])+11.5)/factor-.5

def locked_grid(img,M):
    """Snap to white grid phase only, without refitting the camera."""
    h,w=img.shape[:2]
    center=project(np.linalg.inv(M),[[w/2,h/2]])[0]
    pitch=np.linalg.norm(project(M,[center+[1,0]])[0]-[w/2,h/2])
    pts=corners(img,pitch)
    if len(pts)<8:return
    xy=project(np.linalg.inv(M),pts)
    # The plaza's white intersections are one level above the ground.
    # They cannot be used to translate the whole ground plane.
    xy=xy[~((xy[:,0]>=78)&(xy[:,0]<=100)&(xy[:,1]>=63)&(xy[:,1]<=92))]
    if len(xy)<8:return
    residual=xy-np.floor(xy)-.5
    delta=np.median(residual,axis=0)
    # Placement crosses can be half a terrain cell out in both directions.
    # They are not evidence of camera translation.
    if np.linalg.norm(delta)>.25:return
    good=np.linalg.norm(residual-delta,axis=1)<.065
    if good.sum()<max(8,len(xy)*.75) or np.min(np.ptp(xy[good],axis=0))<2.8:return
    if np.linalg.eigvalsh(np.cov(xy[good].T))[0]<.35:return
    return M,-np.median(residual[good],axis=0),int(good.sum())

def lattice(img,M):
    h,w=img.shape[:2]
    center=project(np.linalg.inv(M),[[w/2,h/2]])[0]
    d=project(M,[center+[1,0],center+[0,1]])-[w/2,h/2]
    sx,sy=np.linalg.norm(d,axis=1)
    pts=corners(img,sx)
    if len(pts)<10:return
    dist=pts[:,None,:]-pts[None,:,:]
    axes=[]
    for i,s in enumerate((sx,sy)):
        both=dist[(abs(dist[:,:,1-i])<s*.17)&(dist[:,:,i]>.72*s)&(dist[:,:,i]<1.33*s)]
        if len(both)<5:return
        axes.append(np.median(both,axis=0))
    base=np.array(axes)
    uv=pts@np.linalg.inv(base)
    phase=np.angle(np.mean(np.exp(2j*np.pi*uv),axis=0))/(2*np.pi)
    ij=np.round(uv-phase)
    ok=np.max(abs(uv-ij-phase),axis=1)<.225
    if ok.sum()<10:return
    ij-=np.round(np.median(ij[ok],axis=0))
    # Fit a north-up plane with perspective along the vertical axis only.
    # Anchor perspective near the optical center to limit extrapolation error.
    for _ in range(3):
        u,v=ij[ok].T
        x,y=(pts[ok]-[w/2,h/2]).T
        ones=np.ones_like(u);z=ones*0
        A=np.vstack([np.array([u,v,ones,z,z,z,-v*x]).T,np.array([z,z,z,u,v,ones,-v*y]).T])
        a,b,c,d,e,f,k=np.linalg.lstsq(A,np.r_[x,y],rcond=None)[0]
        P=np.array([[1,0,w/2],[0,1,h/2],[0,0,1.]])@np.array([[a,b,c],[d,e,f],[0,k,1.]])
        err=np.linalg.norm(project(P,ij)-pts,axis=1)
        ok=err<max(1.8,sx*.035)
        if ok.sum()<10:return
    if np.min(np.ptp(ij[ok],axis=0))<3 or abs(k)>.047 or abs(b)>.16*sx or abs(d)>.16*sx:return
    origin=project(np.linalg.inv(M),[project(P,[[0,0]])[0]])[0]
    return P,np.floor(origin)+.5,int(ok.sum())

def shift(P,xy):
    x,y=xy
    return P@np.array([[1.,0,-x],[0,1,-y],[0,0,1.]])

