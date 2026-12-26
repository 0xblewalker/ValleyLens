"""Registration to a stationary one-cell terrain brush."""
from itertools import product
from time import monotonic
import cv2 as cv
import numpy as np
from lattice import project,corners,shift

def measure(img,M):
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    mask=cv.inRange(hsv,(34,85,135),(86,255,255))
    # Bridge narrow gaps through the translucent outline at water edges.
    mask=cv.morphologyEx(mask,cv.MORPH_CLOSE,np.ones((5,5),np.uint8))
    inv=np.linalg.inv(M)
    found=[]
    for c in cv.findContours(mask,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv.boundingRect(c)
        if min(w,h)<14 or not .84<w/h<1.18 or cv.contourArea(c)<.68*w*h:continue
        if x<=0 or y<=0 or x+w>=img.shape[1] or y+h>=img.shape[0]:continue
        glyph=hsv[y+h//5:y+4*h//5,x+w//5:x+4*w//5]
        if np.mean((glyph[:,:,1]<65)&(glyph[:,:,2]>180))<.045:continue
        center=np.array([x+(w-1)/2,y+(h-1)/2])
        q=project(inv,[center])[0]
        axes=project(M,q+np.eye(2))-center
        size=np.linalg.norm(axes,axis=1)
        if np.max(abs([w,h]/size-1))>.085:continue
        if np.all((q>=[78,63])&(q<=[100,92])):continue
        found.append((center,q,size,w,h))
    if len(found)!=1:raise ValueError('请在平地露出一个绿色单格笔刷')
    center,q,size,w,h=found[0]
    # Match nearby white intersections to half-integer offsets from the tip.
    r=int(max(w,h)*5)
    x,y=np.maximum(0,center.astype(int)-r)
    pts=corners(img[y:y+2*r,x:x+2*r],size[0],.68)+[x,y]
    if len(pts)<6:raise ValueError('请让笔刷周围多露出几格白线')
    delta=project(inv,pts)-q
    grid=np.floor(delta)+.5
    valid=(np.max(abs(delta-grid),axis=1)<.115)&(np.max(abs(grid),axis=1)<=4.5)
    offsets=grid[valid]
    if len(offsets)<6 or min(np.ptp(offsets,axis=0))<2:
        raise ValueError('笔刷和白格不一致，请换到开阔平地')
    ratio=(offsets*delta[valid]).sum()/(offsets**2).sum()
    if abs(ratio-1)>.038:raise ValueError('格距差异较大，请恢复原缩放或重新定位')
    # Use the observed brush footprint, leaving room for the two-pixel stroke.
    radius=np.clip((np.array([w,h])-2)/(2*size),.44,.495)
    return center,q,radius

def choices(q):
    nearest=np.rint(q).astype(int)
    options=[]
    for value,n in zip(q,nearest):
        options.append([n,n+(1 if value>n else -1)] if abs(value-n)>=.40 else [n])
    return [np.array(p) for p in product(*options) if 0<=p[0]<169 and 0<=p[1]<140]

class Brush:
    def __init__(self):
        self.radius=None
        self.notice=(0,'')
        self.pending=None
        self.cycle=None

    def request(self):
        self.pending=(monotonic()+4,None)
        self.notice=(monotonic()+4,'笔刷校准中，请停稳')

    def check(self,img,M):
        if self.pending is None:return
        until,prior=self.pending
        now=monotonic()
        if now>until:
            self.pending=None
            self.notice=(now+4,'笔刷校准超时，请停稳后重试')
            return
        try:center,q,radius=measure(img,M)
        except ValueError as exc:
            self.pending=None
            self.notice=(now+4,str(exc))
            return
        if prior is None or np.linalg.norm(center-prior[0])>2 or np.linalg.norm(q-prior[1])>.045:
            self.pending=until,(center,q,radius)
            return
        self.pending=None
        cells=choices(q)
        index=0
        if self.cycle is not None:
            deadline,point,old,i=self.cycle
            if now<deadline and np.linalg.norm(point-center)<3 and np.linalg.norm(q-old[i])<.08:
                cells,index=old,(i+1)%len(old)
        if not cells:
            self.notice=(now+4,'笔刷超出地图范围')
            return
        cell=cells[index]
        self.radius=tuple((radius+prior[2])*.5)
        self.cycle=now+8,center,cells,index
        msg=f'笔刷已对齐 X{cell[0]} Y{cell[1]}'
        if len(cells)>1:msg+=f' · 候选 {index+1}/{len(cells)}，再按 Ctrl+Alt+B 切换'
        self.notice=(now+8,msg)
        return shift(M,cell-q)
