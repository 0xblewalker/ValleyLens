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

def align_dashes(H,edges,horizontal,vertical):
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
        valid &= abs(error)<.16
        if valid.sum()<6:continue
        median=np.median(error[valid])
        good=valid & (abs(error-median)<.035)
        if good.sum()<max(6,.7*valid.sum()) or np.ptp(xy[good,direction])<2:continue
        correction[axis]=-np.median(error[good])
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

