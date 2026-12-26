import cv2 as cv
import numpy as np
import shore_lock
from lattice import project,shift
from coordinates import grid_scan
from vision import validate

def strokes(im,*,isolated=None):
    h,w=im.shape[:2]
    b,g,r=cv.split(im.astype(np.float32))
    # On snow even yellow turns pale pink. Look for local warm contrast.
    v=r-b
    mask=np.uint8((v-cv.blur(v,(21,21))>23)&(r>135)&(g>108))*255
    # Coastal lines can lie inside the margins. Exclude controls individually.
    for l,t,rgt,bot in [(0,0,.30,.093),(.82,0,1,.103),(.89,.135,1,.22),
                         (.92,.31,1,.615),(0,.88,.35,1),(.75,.88,1,1)]:
        mask[int(t*h):int(bot*h),int(l*w):int(rgt*w)]=0
    mask[:18]=mask[-5:]=0
    mask[:,:5]=mask[:,-5:]=0
    _,labels,s,c=cv.connectedComponentsWithStats(mask)
    x,y,a,b,n=s.T
    keep=(n>12)&(n<520)&(np.maximum(a,b)<55)&(np.minimum(a,b)<=13)&(np.maximum(a,b)>=7)
    if isolated is not None:
        # A one-cell ledge may have only one isolated dash beside a bend.
        isolated.extend((c[keep&(a>1.85*b)],c[keep&(b>1.85*a)]))
    core=keep&(y>=int(.137*h))&(y<int(.87*h))&(x>=int(.02*w))&(x<int(.91*w))
    if (core&(a>1.85*b)).sum()>=8 and (core&(b>1.85*a)).sum()>=8:
        return np.uint8(keep[labels])*255,c[core&(a>1.85*b)],c[core&(b>1.85*a)]
    def aligned(pts):
        if not 3<=len(pts)<=450:return np.empty((0,2))
        u,v=(pts[:,None]-pts).transpose(2,0,1)
        matches=pts[((abs(v)<4)&(abs(u)>10)&(abs(u)<65)).any(axis=1)]
        return matches if len(matches)>=6 else pts
    return np.uint8(keep[labels])*255,aligned(c[keep&(a>1.85*b)]),aligned(c[keep&(b>1.85*a)][:,::-1])[:,::-1]

def phase(v,pitch):
    t=np.exp(2j*np.pi*v/pitch).mean()
    return np.angle(t)*pitch/(2*np.pi),abs(t)

def guesses(horiz,vert):
    if min(len(horiz),len(vert))<3:return
    steps=[]
    for a in (horiz,vert[:,::-1]):
        u,v=(a[:,None]-a).reshape(-1,2).T
        steps.extend(u[(abs(v)<3.5)&(u>11)&(u<60)])
    if len(steps)<6:return
    hist=np.bincount(np.rint(steps).astype(int),minlength=65)
    step=np.argmax(np.convolve(hist,[1,2,3,2,1],'same'))
    d=np.array(steps)
    half=d[abs(d-step/2)<step*.09]
    if len(half)>=.7*hist[step] and len(half)>=6:step=np.median(half)
    period=np.median(d[abs(d-step)<2.5])
    # Approximately 1.8 dash periods per cell. Refine against parallel runs.
    options=[]
    for size in period*np.linspace(1.68,2.22,136):
        x,fx=phase(vert[:,0],size)
        y,fy=phase(horiz[:,1],size)
        options.append((fx+fy-.65*abs(size/period-1.82),size,x,y))
    for score,s,x,y in sorted(options,reverse=True)[:1]:
        if score>1.38:yield np.array([[s,0,x],[0,s,y],[0,0,1.]])

def keyset(edges):
    return {(x,y,int(x==u)) for x,y,u,v in edges.tolist()}

def read_edges(im,mask,H):
    return shore_lock.observations(im,shift(H,[.5,.5]),mask)

def short_step(im,mask,P,edges):
    """Match whole connected staircases, including steps in the same direction."""
    model_points=keyset(edges)
    found=[]
    for delta in (0,.5):
        # Placement grid intersections can be terrain grid centres.
        Q=shift(P,[delta,delta])
        obs=shore_lock.observations(im,Q,mask)
        if not 10<=len(obs)<=180:continue
        links={}
        for e in obs:
            for p in endpoints(e):links.setdefault(p,set()).add(e)
        while obs:
            start=obs.pop()
            component={start}
            stack=[start]
            while stack:
                for p in endpoints(stack.pop()):
                    new=links[p]&obs
                    stack.extend(new)
                    component.update(new)
                    obs.difference_update(new)
            if len(component)<10:continue
            turns=sum(len(links[p])==2 and len({e[2] for e in links[p]})==2
                      for p in {p for e in component for p in endpoints(e)})
            if turns<4:continue
            x,y,d=min(component)
            for u,v,k in model_points:
                if k!=d:continue
                dx,dy=u-x,v-y
                if not all((a+dx,b+dy,t) in model_points for a,b,t in component):continue
                H=shift(Q,[dx-.5,dy-.5])
                try:validate(H,im.shape)
                except ValueError:continue
                found.append((dx+delta,dy+delta,H))
    if len({(x,y) for x,y,_ in found})==1:return found[0][2]

def locate(im,mask,horiz,vert,edges,allow_grid=True):
    for P in guesses(horiz,vert):
        obs=shore_lock.observations(im,P,mask)
        try:return shore_lock.register(obs,edges,P,0,im.shape)[0]
        except ValueError:
            # Two narrow ledges can give four connected bends but only
            # two cross-axis edges. Require one unique continuous match.
            if len(obs)>=10 and min(sum(d==axis for _,_,d in obs) for axis in (0,1))==2:
                candidate=short_step(im,mask,P,edges)
                if candidate is not None:return candidate
    if not allow_grid or min(len(horiz),len(vert))<2:raise ValueError('沿岸移到有几个台阶的拐角')
    try:P,n=grid_scan(im)
    except ValueError:raise ValueError('朝北拉远，鼠标停在黄线旁的平地上显示白格') from None
    result=short_step(im,mask,P,edges)
    if result is not None:return result
    return shore_lock.register(shore_lock.observations(im,P,mask),edges,P,n,im.shape)[0]

def endpoints(key):
    x,y,v=key
    return ((x,y),(x+1-v,y+v))

