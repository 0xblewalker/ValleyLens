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
    """Test grid centres for the gold mosaic, green rim and plaza paving."""
    import cv2 as cv
    P,_=grid
    h,w=img.shape[:2]
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    # The mosaic sits ~0.17 cells south of its projected white tile centre.
    # Short grid fits are most reliable near their observed intersections.
    xy=np.indices((23,23)).reshape(2,-1).T-11+[.5,.67]
    uv=project(P,xy)
    keep=((uv>[.12*w,.14*h])&(uv<[.88*w,.86*h])).all(axis=1)
    xy,uv=xy[keep],uv[keep]
    if not len(xy):return
    angles=np.arange(80)*np.pi/40
    unit=np.column_stack((np.cos(angles),np.sin(angles)))
    def ring(radius,gold):
        sample=xy[:,None,:]+radius*unit
        px=project(P,sample).reshape(len(xy),-1,2)
        u,v=np.rint(px).astype(int).transpose(2,0,1)
        ok=(u>=0)&(u<w)&(v>=0)&(v<h)
        hue,sat,value=hsv[v.clip(0,h-1),u.clip(0,w-1)].transpose(2,0,1)
        hit=((hue>=7)&(hue<=33)&(sat>55) if gold else
             (hue>=34)&(hue<=111)&(sat>36))
        count=ok.sum(1)
        return ((hit&ok&(value>52)).sum(1)/np.maximum(count,1))*(count>=54)
    scores=np.stack([ring(.74,True),ring(1.98,True),ring(2.6,False),
                     ring(3.8,False),ring(4.6,False)])
    mean=scores.mean(0)
    order=np.argsort(-mean)
    i=order[0]
    if scores[:,i].min()<.40 or mean[i]<.67:return
    if len(order)>1 and mean[i]-mean[order[1]]<.07:return
    return uv[i]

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

