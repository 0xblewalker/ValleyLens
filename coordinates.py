"""Hexia terrain coordinates: integer tile centres, north up, y south."""
import numpy as np
from lattice import project,shift,lattice
from vision import validate

# PetitOverlay's canvas starts on a terrain tile boundary, half a tile before
# its centre. The flower is centred 10 tiles north of the plaza's south side.
FLOWER=(89,81)
def address(x,y):
    return f'X {x}   Y {y}   {chr(65+(y+23)//16)}{1+(x+15)//16}'

def cell(M,pixel):
    p=project(np.linalg.inv(M),[pixel])[0]
    x,y=np.floor(p+.5).astype(int)
    if 0<=x<169 and 0<=y<140:return int(x),int(y)

def tile(M,xy):
    return project(M,np.float32(xy)+[[-.49,-.49],[.49,-.49],[.49,.49],[-.49,.49]])

def grid_scan(img):
    h,w=img.shape[:2]
    for ratio in (.063,.047,.083,.035,.109):
        step=h*ratio
        for aspect in (.94,.74):
            guess=np.array([[step,0,w/2],[0,step*aspect,h/2],[0,0,1.]])
            grid=lattice(img,guess)
            if grid is None:continue
            P,_,count=grid
            if P[0,0]<0 or P[1,1]<0 or count<12:continue
            return P,count
    raise ValueError('白格不足。拉远镜头，让花心和旁边大片平地白格同时可见，再抓一次。')

def bind(grid,point,shape,known=FLOWER,raised=False):
    P,count=grid
    # P maps lattice intersections, not tile centres. Round only after
    # expressing the clicked point in the local grid.
    local=project(np.linalg.inv(P),[point])[0]
    # The physical flower is slightly below the drawn construction plane.
    # Moving the observed point down would round it into the next row.
    expected=local-([0,.15] if raised else [0,0])
    nearest=np.floor(expected)+.5
    if np.max(abs(expected-nearest))>.43:
        raise ValueError('落点靠近格线，无法判定是哪一格。请核对高度或用已知格中心。')
    offset=np.array(known)-nearest
    M=shift(P,offset)
    validate(M,shape)
    return M

def flower_candidate(img,grid):
    """Find the orange centre, surrounding gold band and teal pavement."""
    import cv2 as cv
    P,_=grid
    h,w=img.shape[:2]
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    gold=cv.inRange(hsv,(5,45,85),(33,255,255))
    teal=cv.inRange(hsv,(76,40,55),(111,255,255))
    step=np.linalg.norm(project(P,[(1,0),(0,0)])[0]-project(P,[(0,0)])[0])
    radius=max(2,int(.16*step))
    joined=cv.morphologyEx(gold,cv.MORPH_CLOSE,cv.getStructuringElement(cv.MORPH_ELLIPSE,(2*radius+1,)*2))
    candidates=[]
    for contour in cv.findContours(joined,cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b=cv.boundingRect(contour)
        if not 1.35*step<a<5.6*step or not .56<b/a<1.23:continue
        pt=np.array([x+a/2,y+b/2])
        if not (.12*w<pt[0]<.88*w and .14*h<pt[1]<.86*h):continue
        center=project(np.linalg.inv(P),[pt])[0]
        t=np.arange(80)*np.pi/40
        def fraction(mask,r):
            u,v=np.rint(project(P,center+r*np.column_stack((np.cos(t),np.sin(t))))).astype(int).T
            ok=(u>=0)&(u<w)&(v>=0)&(v<h)
            return np.mean(mask[v[ok],u[ok]]>0) if ok.sum()>40 else 0
        measures=[fraction(gold,.74),fraction(gold,1.98),fraction(teal,3.8),fraction(teal,4.6)]
        if min(measures)>.29 and np.mean(measures)>.58:candidates.append((np.mean(measures),pt))
    if not candidates:return
    _,best=max(candidates,key=lambda p:p[0])
    if any(np.linalg.norm(p-best)>.38*step for _,p in candidates):return
    return best

def nudge(M,dx,dy):
    # Offset the projected blueprint in screen grid directions.
    return M@np.array([[1.,0.,dx],[0.,1.,dy],[0.,0.,1.]])

def grid_lines(M,w,h):
    """Project the same tile boundaries used by cell() onto the viewport."""
    inv=np.linalg.inv(M)
    corners=project(inv,[[0,0],[w,0],[w,h],[0,h]])
    low=np.maximum(np.floor(corners.min(axis=0)-.5).astype(int),0)
    high=np.minimum(np.ceil(corners.max(axis=0)+.5).astype(int),[169,140])
    if np.any(low>=high):return
    x0,y0=low-.5
    x1,y1=high-.5
    for axis in (0,1):
        for i in range(low[axis],high[axis]+1):
            p=i-.5
            pts=[[p,y0],[p,y1]] if axis==0 else [[x0,p],[x1,p]]
            a,b=project(M,pts)
            if np.max(np.abs([*a,*b]))>10*max(w,h):continue
            yield a,b,(i%5==0),axis,i

def paint_grid(canvas,M,w,h,scale=1.,offset=(0,0),labels=False):
    if isinstance(M,tuple):
        mesh,cam=M
        return mesh.paint(canvas,cam,scale,offset)
    for a,b,major,axis,i in grid_lines(M,w,h):
        c,d=a*scale+offset,b*scale+offset
        canvas.create_line(*c,*d,fill='#c9fff3' if major else '#cde2df',
                           dash=(5,5) if major else (1,6),width=1)
        if not labels or not major or i>=(169,140)[axis]:continue
        fixed=112 if axis==0 else 60
        along=1-axis
        if abs(b[along]-a[along])<1:continue
        fraction=(fixed-a[along])/(b[along]-a[along])
        if not 0<=fraction<=1:continue
        pos=a+fraction*(b-a)
        xy=project(np.linalg.inv(M),[pos])[0]
        xy[axis]=i
        x,y=project(M,[xy])[0]
        if 0<x<w and 0<y<h:
            canvas.create_rectangle(x-22,y-10,x+22,y+10,fill='#15373d',outline='')
            canvas.create_text(x,y,text='XY'[axis]+str(i),fill='#defff2',font=('Consolas',10,'bold'))

