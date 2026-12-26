"""Find a unique map translation from the yellow construction boundary."""
import cv2 as cv
import numpy as np
from collections import Counter
from lattice import project,shift
from vision import validate
from coordinates import grid_scan

def observations(img,P,mask=None):
    if mask is None:mask=cv.inRange(cv.cvtColor(img,cv.COLOR_BGR2HSV),(20,120,180),(25,230,255))
    else:mask=mask.copy()
    # Exclude broad warm terrain patches and gold HUD buttons.
    mask[cv.blur(mask,(17,17))>165]=0
    y,x=np.nonzero(mask)
    if len(x)<90 or len(x)>mask.size*.16:return set()
    xy=project(np.linalg.inv(P),np.column_stack((x,y)))
    edges=set()
    for vertical in (0,1):
        along=xy[:,vertical]
        across=xy[:,1-vertical]
        frac=along%1
        ok=(abs(across-np.round(across))<.18)&(frac>.1)&(frac<.9)
        bins=Counter(zip(np.floor(along[ok]).astype(int),np.rint(across[ok]).astype(int),
                         (frac[ok]*10).astype(int)))
        hits=Counter((a,b) for (a,b,k),n in bins.items() if n>=2)
        for (a,b),n in hits.items():
            if n>=4:edges.add((int(b),int(a),1) if vertical else (int(a),int(b),0))
    # An outline has at most two incident segments per corner. Dense
    # crosshatching from a construction overlay is not part of the shore.
    def ends(e):
        x,y,v=e
        return (x,y),(x+1-v,y+v)
    degree=Counter(p for e in edges for p in ends(e))
    return {e for e in edges if all(degree[p]<=2 for p in ends(e))}

def level_coast(img,H,edges,raw):
    """Near-nadir only. Fit screen -> map similarity to dash normals on both axes."""
    if min(map(len,raw))<6:return
    h,w=img.shape[:2]
    inv=np.linalg.inv(H)
    center=project(inv,[[w/2,h/2]])[0]
    unit=project(H,center+np.eye(2))-[w/2,h/2]
    pitch=np.linalg.norm(unit[0])
    if not .045*h<pitch<.08*h or np.max(abs(unit/pitch-np.eye(2)))>.065:return
    keys={(int(x),int(y),int(x==u)) for x,y,u,v in edges}
    rows=[];targets=[];old=[];groups=[]
    for d,pts in enumerate(raw):
        q=project(inv,pts)+.5
        axis=1-d
        residual=q[:,axis]-np.rint(q[:,axis])
        q[:,axis]=np.rint(q[:,axis])
        valid=np.array([(x,y,d) in keys for x,y in np.floor(q).astype(int)])
        valid&=abs(residual)<.43
        if valid.sum()<6:return
        u,v=(pts[valid]-[w/2,h/2]).T/pitch
        one=np.ones_like(u)
        rows.extend(np.column_stack((u,v,one,0*one) if d else (v,-u,0*one,one)))
        targets.extend(q[valid,axis]-.5)
        old.extend(residual[valid])
        groups.extend([d]*len(u))
    A=np.array(rows);target=np.array(targets);groups=np.array(groups)
    weight=np.ones(len(A))
    for _ in range(5):
        c,s,x,y=np.linalg.lstsq(A*weight[:,None],target*weight,rcond=None)[0]
        err=abs(A@[c,s,x,y]-target)
        weight=np.minimum(1.,.025/np.maximum(err,1e-6))
    if abs(np.hypot(c,s)-1)>.016 or abs(s)>.055 or c<0:return
    # Keep the locked centre pitch. A short vertical run alone is a poor
    # estimate of scale across the full width of the viewport.
    c,s=np.array([c,s])/np.hypot(c,s)
    intercept=target-A[:,:2]@[c,s]
    x,y=[np.median(intercept[groups==d]) for d in (1,0)]
    err=abs(A@[c,s,x,y]-target)
    good=err<.048
    for d in (0,1):
        subset=good&(groups==d)
        if subset.sum()<max(6,.72*(groups==d).sum()):return
        if np.ptp(A[subset,1])<4 or np.ptp(target[subset])<1:return
    if good.sum()<22 or np.ptp(target[good])<2:return
    if np.quantile(abs(np.array(old)[good]),.85)<.085:return
    if np.ptp(np.array(old)[good])<.115:return
    T=np.array([[c,s,0.],[-s,c,0.],[0.,0.,pitch]])/pitch
    T[:2,2]=[x,y]-T[:2,:2]@[w/2,h/2]
    pose=np.linalg.inv(T)
    try:validate(pose,img.shape)
    except ValueError:return
    # Check independent terrain intersections before removing perspective.
    from lattice import corners
    points=corners(img,pitch,.69)
    if len(points)<8:return
    phase=project(T,points)%1-.5
    aligned=np.linalg.norm(phase,axis=1)<.105
    if aligned.sum()<max(8,.5*len(points)):return
    return pose

def absolute_offset(img,H,edges,mask,raw):
    """Recover the map origin from the full boundary, independent of tracked XY."""
    from shore_survey import read_edges
    inv=np.linalg.inv(H)
    phase=[]
    for axis,points in enumerate(raw[::-1]):
        if not 3<=len(points)<=400:return
        # Consensus modulo one tile includes the half-cell centre convention.
        q=project(inv,points)[:,axis]+.5
        diff=(q[None,:]-q[:,None]+.5)%1-.5
        agree=abs(diff)<.075
        j=agree.sum(axis=1).argmax()
        if agree[j].sum()<max(3,len(q)*.28):return
        phase.append((q[j]+np.median(diff[j,agree[j]])+.5)%1-.5)
    snapped=shift(H,-np.array(phase))
    seen=read_edges(img,mask,snapped)
    if not 12<=len(seen)<=150:return
    try:
        pose,n,_=register(seen,edges,shift(snapped,[.5,.5]),0,img.shape)
    except ValueError:return
    if n<max(12,.67*len(seen)):return
    offset=validate(H,img.shape)-validate(pose,img.shape)
    dx,dy=np.rint(offset-phase).astype(int)
    hit={(int(x)+dx,int(y)+dy,int(x==u)) for x,y,u,v in edges}&seen
    # Reject disconnected HUD fragments and single right angles.
    ends=[set(),set()]
    for x,y,d in hit:
        ends[d].update(((x,y),(x+1-d,y+d)))
    bends=ends[0]&ends[1]
    if len(bends)<4 or np.ptp(list(bends),axis=0).max()<4:return
    # Only refine the phase with dashes that sit on the winning contour.
    refined=align_dashes(pose,edges,*raw)
    return validate(H,img.shape)-validate(refined,img.shape)

def terrace_offset(img,H,edges,horizontal,vertical):
    """Resolve a fractional slip along a coast using separated one-tile steps."""
    from lattice import corners
    inv=np.linalg.inv(H)
    h,w=img.shape[:2]
    origin=project(inv,[[w/2,h/2]])[0]
    pitch=np.linalg.norm(project(H,[origin+[1,0]])[0]-[w/2,h/2])
    if not 25<pitch<150:return
    keys={(int(x),int(y),int(x==u)) for x,y,u,v in edges}
    if min(len(horizontal),len(vertical))<2:return
    pts=[project(inv,p)+.5 for p in (horizontal,vertical)]
    for d in (0,1):
        # Work in coordinates along the short ledge and along the main run.
        if len(pts[1-d])<6:continue
        short=pts[d] if not d else pts[d][:,::-1]
        long=pts[1-d] if not d else pts[1-d][:,::-1]
        def key(x,y,v):return (y,x,1-v) if d else (x,y,v)
        votes=[]
        for u,v in short:
            x=int(np.floor(u))
            if not .12<u-x<.88:continue
            for y in (int(np.floor(v)),int(np.ceil(v))):
                if not .15<abs(v-y)<.78 or key(x,y,0) not in keys:continue
                if not any(key(x,y-k,1) in keys and key(x+1,y-1+k,1) in keys for k in (0,1)):continue
                votes.append((x,y,v-y))
        if len(votes)<2:continue
        groups=[]
        for _,_,offset in votes:
            group={(x,y):z for x,y,z in votes if abs(z-offset)<.075}
            if len(group)<2 or np.ptp([y for x,y in group])<3:continue
            groups.append(np.median(list(group.values())))
        if not groups or np.ptp(groups)>.09:continue
        dy=np.median(groups)
        across=[]
        for u,v in long:
            x=round(float(u))
            if abs(u-x)<.13 and key(x,int(np.floor(v-dy)),1) in keys:
                across.append((u-x,v))
        if len(across)<6 or np.ptp([v for _,v in across])<3:continue
        delta=np.array([np.median([x for x,_ in across]),dy])
        if d:delta=delta[::-1]
        # The corners fix the sub-cell phase, never the ambiguous row number.
        hits=corners(img,pitch,.69)
        if len(hits)<8:return
        xy=project(inv,hits)
        residual=(xy-delta)%1-.5
        good=np.linalg.norm(residual,axis=1)<.085
        if good.sum()<max(8,.4*len(xy)) or min(np.ptp(xy[good],axis=0))<2.8:return
        cells=np.floor(xy[good]-delta)
        cells-=cells.mean(axis=0)
        if np.linalg.eigvalsh(cells.T@cells/len(cells))[0]<.28:return
        if np.linalg.norm(np.linalg.lstsq(cells,residual[good],rcond=None)[0],2)>.02:return
        return delta+np.median(residual[good],axis=0)

def whole_step(H,edges,horizontal,vertical):
    """Resolve a one-row/column slip from two visible, connected steps."""
    if min(len(horizontal),len(vertical))<2:return
    inv=np.linalg.inv(H)
    keys={(int(x),int(y),int(x==u)) for x,y,u,v in edges}
    observed=set()
    for d,points in enumerate((horizontal,vertical)):
        q=project(inv,points)+.5
        if d:q=q[:,::-1]
        for along,across in q:
            i,j=int(np.floor(along)),round(float(across))
            if abs(across-j)<.105 and .06<along-i<.94:
                observed.add((j,i,1) if d else (i,j,0))
    if len(observed)<14:return
    scores=[]
    for dx in (-1,0,1):
        for dy in (-1,0,1):
            hits={(x-dx,y-dy,d) for x,y,d in observed if (x-dx,y-dy,d) in keys}
            turns=0
            for x,y,d in hits:
                if d:
                    turns+=int(any((x-1,y+k,0) in hits and (x,y+1-k,0) in hits for k in (0,1)))
                else:
                    turns+=int(any((x+k,y-1,1) in hits and (x+1-k,y,1) in hits for k in (0,1)))
            scores.append((len(hits)+4*turns,dx,dy,turns,hits))
    scores.sort(key=lambda s:s[0],reverse=True)
    score,dx,dy,turns,hits=scores[0]
    if abs(dx)+abs(dy)!=1 or turns<2 or score-scores[1][0]<5:return
    if len(hits)<.64*len(observed):return
    # Demand three separate runs normal to the proposed correction.
    d=int(bool(dx))
    runs=Counter((x if d else y) for x,y,v in hits if v==d)
    if sum(n>=3 for n in runs.values())<3:return
    return np.array([dx,dy],float)

def grid_supports_ledge(img,H,center,delta):
    """Only use local white intersections to corroborate a yellow dash."""
    from lattice import corners
    pixel,adjacent=project(H,[center,center+[1,0]])
    pitch=np.linalg.norm(adjacent-pixel)
    if not 25<pitch<150:return False
    x,y=np.maximum(0,np.floor(pixel-5*pitch).astype(int))
    right,bottom=np.ceil(pixel+5*pitch).astype(int)
    patch=img[y:bottom,x:right]
    if min(patch.shape[:2])<2*pitch:return False
    points=corners(patch,pitch,.74)+[x,y]
    if len(points)<6:return False
    xy=project(np.linalg.inv(H),points)
    ok=np.linalg.norm((xy-delta)%1-.5,axis=1)<.085
    return ok.sum()>=max(6,.35*len(xy)) and min(np.ptp(xy[ok],axis=0))>1.7

def ledge_offset(H,edges,raw,img=None):
    """A one-tile jog has only two dashes. Require both flanking runs."""
    if len(raw)!=2 or min(map(len,raw))<1:return
    inv=np.linalg.inv(H)
    pts=[project(inv,p)+.5 for p in raw]
    keys={(int(x),int(y),int(x==u)) for x,y,u,v in edges}
    votes=[]
    for d in (0,1):
        if len(pts[1-d])<6:continue
        short=pts[d][:,::1-2*d]
        long=pts[1-d][:,::1-2*d]
        def key(x,y,v):return (y,x,1-v) if d else (x,y,v)
        for x,y in set(map(tuple,np.floor(short+[0,.5]).astype(int))):
            if key(x,y,0) not in keys:continue
            for sign in (-1,1):
                residuals=[]
                for side in (0,1):
                    u=x+side
                    direction=sign*(1-2*side)
                    if not all(key(u,y+k*direction-int(direction<0),1) in keys for k in range(2)):break
                    distance=(long[:,1]-y)*direction
                    ok=(distance>.35)&(distance<4.5)&(abs(long[:,0]-u)<.18)
                    if ok.sum()<3 or np.ptp(distance[ok])<1:break
                    residuals.append(np.median(long[ok,0]-u))
                if len(residuals)!=2 or np.ptp(residuals)>.065:continue
                dx=np.mean(residuals)
                u,v=(short-[x+dx,y]).T
                ok=(u>.035)&(u<.965)&(abs(v)<.34)
                if ok.sum() not in (1,2):continue
                delta=np.array([dx,np.mean(v[ok])])[::1-2*d]
                if ok.sum()==1:
                    center=np.array([x,y-.5])[::1-2*d]
                    if img is None or not grid_supports_ledge(img,H,center,delta):continue
                elif not .36<np.ptp(u[ok])<.73 or np.ptp(v[ok])>.046:continue
                votes.append(delta)
    if votes and np.max(np.ptp(votes,axis=0))<.07:return np.median(votes,axis=0)

def align_dashes(H,edges,horizontal,vertical,*,trusted=None,local=False):
    """Refine only the two translations after an unambiguous registration."""
    keys={(int(x),int(y),int(x==u)) for x,y,u,v in edges}
    correction=np.zeros(2)
    for direction,pts in enumerate((horizontal,vertical)):
        if len(pts)<6:continue
        axis=1-direction
        xy=project(np.linalg.inv(H),pts)+.5
        error=xy[:,axis]-np.rint(xy[:,axis])
        xy[:,axis]=np.rint(xy[:,axis])
        valid=np.array([(x,y,direction) in keys for x,y in np.floor(xy).astype(int)])
        valid &= abs(error)<(.4 if local else .16)
        if valid.sum()<6:continue
        median=np.median(error[valid])
        good=valid & (abs(error-median)<.035)
        if good.sum()<max(6,.7*valid.sum()) or np.ptp(xy[good,direction])<2:continue
        if abs(median)>=.16 and (good.sum()<9 or np.ptp(xy[good,direction])<4):continue
        correction[axis]=-np.median(error[good])
        if trusted is not None:trusted[axis]=True
    return shift(H,correction)

def match(img,edges,grid=None):
    from shore_survey import strokes
    stroke_data=strokes(img)
    H,n,k=initial_match(img,edges,grid,stroke_data)
    refined=align_dashes(H,edges,*stroke_data[1:])
    try:validate(refined,img.shape)
    except ValueError:return H,n,k
    return refined,n,k

def initial_match(img,edges,grid,stroke_data):
    """Use survey contrast and connected steps when the HSV pass fails."""
    from shore_survey import locate,read_edges,keyset,short_step
    if grid is None:
        try:grid=grid_scan(img)
        except ValueError:pass
    if grid is not None:
        P,count=grid
        try:return register(observations(img,P),edges,P,count,img.shape)
        except ValueError:pass
    mask,a,b=stroke_data
    if min(len(a),len(b))<2:
        raise ValueError('当前画面缺少转角，沿黄线移动到阶梯处')
    if grid is not None:
        P,count=grid
        H=short_step(img,mask,P,edges)
        if H is None:
            try:return register(observations(img,P,mask),edges,P,count,img.shape)
            except ValueError:pass
    else:H=None
    if H is None:
        # Dash spacing alone gives an approximate planar pose.
        try:H=locate(img,mask,a,b,edges,allow_grid=False)
        except ValueError:
            raise ValueError('这段黄线无法唯一定位，露出更多台阶，鼠标停在旁边平地') from None
        count=0
    hits=read_edges(img,mask,H)&keyset(edges)
    if len(hits)<10:raise ValueError('当前可匹配的黄线太短，请拉远到能看见多个转角')
    return H,len(hits),count

def register(seen,edges,P,count,shape):
    if not 10<=len(seen)<=180:raise ValueError('黄线不足，请让多个台阶和白格同时入镜')
    model=[[],[]]
    for x,y,u,v in edges:model[int(x==u)].append((int(x),int(y)))
    votes=Counter()
    for x,y,d in seen:
        votes.update((i-x,j-y,d) for i,j in model[d])
    options=[]
    for (x,y,d),a in votes.items():
        if d:continue
        b=votes[x,y,1]
        if min(a,b)<3 or a+b<max(10,.58*len(seen)):continue
        pose=shift(P,[x-.5,y-.5])
        try:validate(pose,shape)
        except ValueError:continue
        score=a+b+2*min(a,b)
        options.append((score,x,y,pose,a+b))
    options.sort(reverse=True,key=lambda item:item[0])
    if not options or (len(options)>1 and options[0][0]-options[1][0]<max(3,.10*options[0][0])):
        raise ValueError('黄线位置不唯一，请多露出几个不同宽度的拐角')
    _,x,y,pose,n=options[0]
    # Reject a single L or two long, straight edges even with many pixels.
    hit={(i-x,j-y,d) for d in (0,1) for i,j in model[d]} & seen
    if max(len({a for a,b,d in hit if d}),len({b for a,b,d in hit if not d}))<3:
        raise ValueError('黄线拐角太少，请沿岸移动一点')
    return pose,n,count

