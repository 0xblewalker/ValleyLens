"""North-up outer corners, in construction-boundary vertex coordinates."""
import numpy as np
from lattice import project

# Intersections of the two main runs (virtual, since each corner is stepped).
CORNERS=(('西北角',17,7,1,1),('东北角',154,7,-1,1),
         ('西南角',14,122,1,-1),('东南角',152,125,-1,-1))

def peaks(points,axis,pitch):
    v=points[:,axis]
    count=(abs(v[:,None]-v)<.22*pitch).sum(1)
    result=[]
    for j in np.argsort(-count):
        if count[j]<4 or len(result)>=7:break
        if all(abs(v[j]-x)>.43*pitch for x in result):
            result.append(np.median(v[abs(v-v[j])<.22*pitch]))
    return result

def recognize(img,edges,raw,pitch=None,*,only=None):
    h,w=img.shape[:2]
    if min(map(len,raw))<5 or max(map(len,raw))>260:return
    nominal=h*60.8/1080
    step=pitch if pitch is not None else nominal
    if not .82*nominal<step<1.14*nominal:return
    # Restrict matching to the actual two arms and short connecting ledges.
    xs=peaks(raw[1],0,step)
    ys=peaks(raw[0],1,step)
    if not xs or not ys:return
    points=np.vstack(raw)
    d=np.repeat([0,1],list(map(len,raw)))
    i=np.arange(len(d))
    ones=np.ones(len(d))
    a,b=points.T/step
    A=np.column_stack((np.where(d,a,b),np.where(d,b,-a),d,ones-d))
    options=[]
    for name,x,y,sx,sy in CORNERS:
        if only is not None and name!=only:continue
        # Unit edge lookup covering offsets [-16,16] about this corner.
        table=np.zeros((33,33,2),bool)
        subset=edges[(abs(edges[:,0]-x)<=16)&(abs(edges[:,1]-y)<=16)].astype(int)
        table[subset[:,0]-x+16,subset[:,1]-y+16,(subset[:,0]==subset[:,2]).astype(int)]=1
        for u in xs:
            if not 0<=u+sx*4*step<w:continue
            for v in ys:
                if not 0<=v+sy*4*step<h:continue
                c,s,tx,ty=1.,0.,-u/step,-v/step
                for tol in (.29,.14,.085,.07):
                    q=np.column_stack((c*a+s*b+tx,c*b-s*a+ty))
                    along=q[i,d]
                    across=q[i,1-d]
                    target=np.rint(across)
                    q[i,1-d]=target
                    ix,iy=np.floor(q).astype(int).T
                    valid=(abs(across-target)<tol)&(abs(ix)<=16)&(abs(iy)<=16)
                    valid&=table[(ix+16)%33,(iy+16)%33,d]
                    if valid.sum()<12 or min(np.bincount(d[valid],minlength=2))<4:break
                    if min(np.max((along[valid&(d==j)])*sign) for j,sign in enumerate((sx,sy)))<3.8:break
                    near=valid&(abs(along)<3.5)&(target!=0)
                    if not all(np.any(near&(d==j)) for j in (0,1)):break
                    c,s,tx,ty=np.linalg.lstsq(A[valid],target[valid],rcond=None)[0]
                    if abs(np.hypot(c,s)-1)>.105 or c<0 or abs(s)>.064:break
                else:
                    # Count each occupied edge once, not once per yellow pixel.
                    matched=set(zip(ix[valid],iy[valid],d[valid]))
                    if len(matched)<10 or min(sum(k==j for _,_,k in matched) for j in (0,1))<4:continue
                    if sum(abs(a0)<=3 and abs(b0)<=3 and (a0 if k else b0)!=0 for a0,b0,k in matched)<(3 if sy>0 else 2):continue
                    if abs(np.hypot(c,s)-1)>(.018 if pitch is not None else .095):continue
                    if pitch is not None:
                        c,s=np.array([c,s])/np.hypot(c,s)
                        intercept=target-A[:,:2]@[c,s]
                        tx,ty=[np.median(intercept[valid&(d==j)]) for j in (1,0)]
                    err=abs(A[valid]@[c,s,tx,ty]-target[valid])
                    if np.quantile(err,.85)>.055:continue
                    inv=np.array([[c/step,s/step,tx+x-.5],[-s/step,c/step,ty+y-.5],[0,0,1.]])
                    pose=np.linalg.inv(inv)
                    center=project(inv,[[w/2,h/2]])[0]
                    if not (0<=center[0]<169 and 0<=center[1]<140):continue
                    score=len(matched)+min(8,near.sum())
                    options.append((score,name,pose,len(matched),center))
    if not options:return
    options.sort(key=lambda o:-o[0])
    score,name,H,n,center=options[0]
    if any(v>=score-3 and np.linalg.norm(center-p)>.35 for v,_,_,_,p in options[1:]):return
    return H,name,n
