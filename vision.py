import cv2 as cv
import numpy as np
from lattice import project,lattice,shift
from ground import fit_motion,spread,translate
from lattice import locked_grid
from landmarks import Landmarks
cv.setNumThreads(3)

def validate(M,shape):
    h,w=shape[:2]
    p=project(np.linalg.inv(M),[(w/2,h/2)])[0]
    if not (0<=p[0]<169 and 0<=p[1]<140):raise ValueError('定位超出岛屿')
    d=project(M,p+np.float32([[1,0],[0,1]]))-[w/2,h/2]
    if np.linalg.det(d)<=0 or not (.014*h<np.linalg.norm(d[0])<.14*h and .48<np.linalg.norm(d[1])/np.linalg.norm(d[0])<1.3):
        raise ValueError('比例异常，请重新校准')
    return p

def gray(img):
    return cv.resize(cv.cvtColor(img,cv.COLOR_BGR2GRAY),None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)

def pan_seed(before,after):
    """Vote on camera motion using non-repeating patches outside the brush."""
    a=cv.pyrDown(before);b=cv.pyrDown(after)
    h,w=a.shape
    r=max(10,int(.085*h))
    votes=[]
    for x in (.16,.33,.67,.84):
        for y in (.26,.49,.73):
            i,j=int(w*x)-r,int(h*y)-r
            patch=a[j:j+2*r,i:i+2*r]
            if patch.size==0 or patch.std()<2.2:continue
            score=cv.matchTemplate(b,patch,cv.TM_CCOEFF_NORMED)
            _,peak,_,(u,v)=cv.minMaxLoc(score)
            if peak<.68:continue
            score[max(0,v-3):v+4,max(0,u-3):u+4]=-1
            if peak-cv.minMaxLoc(score)[1]<.07:continue
            votes.append((u-i,v-j))
    if len(votes)<3:return
    vec=np.float32(votes)
    dist=np.linalg.norm(vec[:,None]-vec[None,:],axis=2)
    agree=dist<max(3,h*.021)
    best=agree[agree.sum(axis=1).argmax()]
    if best.sum()>=max(3,len(vec)*.55):return np.median(vec[best],axis=0)*2

def recovery_grid(img,pose):
    """Validate visual recovery against either placement or terrain crosses."""
    observation=lattice(img,pose)
    if observation is None:return None
    P,offset,_=observation
    origin=project(np.linalg.inv(pose),project(P,[[0,0]]))[0]
    # Only switch conventions when BOTH axes agree. This auxiliary grid
    # checks the feature-based pose; it never moves the projection itself.
    if np.max(np.abs(origin-np.rint(origin)))<.12:
        offset=np.rint(origin)
    return shift(P,offset)

class Follow:
    def __init__(self,img,M):
        self.ref=gray(img)
        self.M=M.copy()
        self.origin=validate(M,img.shape)
        self.shape=img.shape
        self.travel=0
        self.since_grid=0
        self.anchor=(self.ref,self.M.copy())
        self.memory=Landmarks()
        self.memory.remember(self.ref,self.M,self.origin)
        self.last_fix='起点'
        self.check_at=0
        self.locked=False
        self.shore_edges=None
        self.shore_pending=None

    def fixed_pose(self,pose):
        if not self.locked:return pose
        h,w=self.shape[:2]
        center=validate(pose,self.shape)
        fixed=translate(self.M,validate(self.M,self.shape)-center)
        probes=project(np.linalg.inv(pose),[[.2*w,.2*h],[.8*w,.2*h],[.5*w,.8*h]])
        delta=np.linalg.norm(project(fixed,probes)-project(pose,probes),axis=1)
        if delta.max()>w*.006:raise ValueError('缩放已锁，请恢复原视角')
        return fixed

    def from_map(self,img,now,check=False):
        pose=self.memory.search(now,check)
        if pose is None:raise ValueError('等待地标连续匹配')
        pose=self.fixed_pose(pose)
        center=validate(pose,img.shape)
        if check:
            drift=np.linalg.norm(center-validate(self.M,img.shape))
            if not .045<drift<.36:raise ValueError('无需小幅纠偏')
        fit=recovery_grid(img,pose)
        if fit is not None:
            w,h=now.shape[::-1]
            check=np.array([[w,h],[.65*w,.75*h],[1.35*w,1.25*h]])
            tiles=project(np.linalg.inv(pose),check)
            pitch=np.linalg.norm(project(pose,[center+[1,0]])[0]-[w,h])
            if np.max(np.linalg.norm(project(fit,tiles)-check,axis=1))>.26*pitch:
                self.memory.pending=None
                raise ValueError('地标与白格不一致')
        self.origin=center
        self.travel=0
        self.since_grid=0
        self.ref=now
        self.M=pose
        self.memory.pending=None
        self.memory.hits+=1
        self.last_fix='地标找回'
        return pose

    def relock(self,img):
        """After a prolonged loss, require distinctive overlap before resuming."""
        if img.shape!=self.shape:raise ValueError('窗口尺寸变化')
        now=gray(img)
        try:return self.from_map(img,now)
        except ValueError:pass
        for ref,M in ((self.ref,self.M),self.anchor):
            try:
                return self.recover(img,now,(ref,M))
            except ValueError:
                continue
        if self.shore_edges is not None:
            from shore_lock import match
            try:
                pose=self.fixed_pose(match(img,self.shore_edges)[0])
            except ValueError:
                self.shore_pending=None
                raise
            center=validate(pose,img.shape)
            prev=self.shore_pending
            self.shore_pending=center
            if prev is not None and np.linalg.norm(prev-center)<.18:
                self.M,self.ref,self.origin=pose,now,center
                self.travel=self.since_grid=0
                self.last_fix='黄线找回'
                self.shore_pending=None
                return pose
        raise ValueError('请移到已走过的地标附近并停稳')
    def step(self,img):
        if img.shape!=self.shape:raise ValueError('窗口尺寸变化')
        now=gray(img)
        try:
            result=self.advance(img,now)
            if self.memory.fixed:
                self.check_at=(self.check_at+1)%48
                if self.check_at in (0,1):
                    try:return self.from_map(img,now,True)
                    except ValueError:return result
            self.memory.pending=None
            return result
        except ValueError as exc:
            if '跟踪丢失' in str(exc):
                try:return self.recover(img,now)
                except ValueError:pass
            return self.from_map(img,now)

    def recover(self,img,now,keyframe=None):
        ref,base=keyframe if keyframe is not None else (self.ref,self.M)
        h,w=now.shape
        roi=np.zeros_like(now)
        roi[int(.14*h):int(.83*h),int(.1*w):int(.9*w)]=255
        sift=cv.SIFT_create(850,contrastThreshold=.018)
        p,d=sift.detectAndCompute(ref,roi)
        q,e=sift.detectAndCompute(now,roi)
        fail=ValueError('地形特征不足')
        if min(len(p),len(q))<14:raise fail
        matcher=cv.BFMatcher()
        reverse={m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(e,d,k=2) if m.distance<.73*n.distance}
        pairs=[(p[m.queryIdx].pt,q[m.trainIdx].pt) for m,n in matcher.knnMatch(d,e,k=2)
               if m.distance<.73*n.distance and reverse.get(m.trainIdx)==m.queryIdx]
        if len(pairs)<12:raise fail
        # Slicing the interleaved matches leaves strided (N, 2) arrays.
        # OpenCV checkVector requires contiguous point storage.
        a,b=np.ascontiguousarray(np.float32(pairs).transpose(1,0,2))
        fit=fit_motion(base,a,b,now.shape,2.2)
        if fit is None:raise fail
        candidate,ok,scale=fit
        candidate=self.fixed_pose(candidate)
        if ok.sum()<12 or ok.mean()<.68 or spread(a[ok],now.shape)<.055:raise fail
        if not .9<scale<1.1 or np.linalg.norm(np.median((b-a)[ok],axis=0))>.4*w:raise fail
        center=validate(candidate,img.shape)
        if keyframe is None and (self.travel>1.35 or np.linalg.norm(center-self.origin)>18):raise ValueError('需重新确认坐标')
        fit=recovery_grid(img,candidate)
        if fit is not None:
            pitch=np.linalg.norm(project(candidate,[center+[1,0]])[0]-[w,h])
            if np.linalg.norm(project(fit,[center])[0]-[w,h])>pitch*.25:raise fail
        if keyframe is not None:
            if ok.sum()<18 or ok.mean()<.75:raise fail
            self.origin=center
            self.travel=0
        self.ref=now
        self.M=candidate
        self.since_grid=10
        self.memory.pending=None
        self.last_fix='近景找回'
        return candidate

    def advance(self,img,now):
        h,w=now.shape
        mask=np.zeros_like(now)
        mask[int(h*.16):int(h*.82),int(w*.16):int(w*.84)]=255
        p=cv.goodFeaturesToTrack(self.ref,260,.012,9,mask=mask)
        fail=ValueError('跟踪丢失，投影已隐藏')
        if p is None or len(p)<15:raise fail
        seed=pan_seed(self.ref,now)
        fast=seed is not None and np.linalg.norm(seed)>4
        opts=dict(winSize=(21,21),maxLevel=2 if fast else 3)
        if fast:
            opts['flags']=cv.OPTFLOW_USE_INITIAL_FLOW
        q,s,e=cv.calcOpticalFlowPyrLK(self.ref,now,p,p+seed if fast else None,**opts)
        back,t,_=cv.calcOpticalFlowPyrLK(now,self.ref,q,p.copy() if fast else None,**opts)
        ok=(s&t).ravel().astype(bool)&(np.linalg.norm(p-back,axis=2).ravel()<.9)&(e.ravel()<18)
        if ok.sum()<max(14,len(p)*.47):raise fail
        a,b=p[ok,0],q[ok,0]
        fit=fit_motion(self.M,a,b,now.shape,locked=self.locked)
        if fit is None:raise fail
        candidate,inliers,scale=fit
        if inliers.mean()<.67 or spread(a[inliers],now.shape)<.036:raise fail
        movement=np.median((b-a)[inliers],axis=0)
        if not .89<scale<1.12 or np.linalg.norm(movement)>(.40 if fast else .21)*w:raise fail
        if fast and np.linalg.norm(movement-seed)>max(7,h*.035):raise fail
        motion_reset=False
        self.since_grid+=1
        if abs(scale-1)>.008 or self.since_grid>=10 or (self.since_grid>=4 and self.travel>.6) or (fast and np.linalg.norm(seed)>h*.12):
            self.since_grid=0
            grid=locked_grid(img,candidate) if self.locked else lattice(img,candidate)
            if grid is not None:
                P,offset,_=grid
                fit=shift(P,offset)
                probes=project(np.linalg.inv(candidate),[[w,h],[.55*w,.65*h],[1.45*w,1.35*h]])
                delta=np.linalg.norm(project(candidate,probes)-project(fit,probes),axis=1).max()
                step=np.linalg.norm(project(candidate,[probes[0]+[1,0]])[0]-[w,h])
                if delta>step*.36:raise ValueError('格线偏移过大，已隐藏。请保持白格可见，重新匹配')
                if delta>step*.055:
                    candidate=fit
                    motion_reset=True
                # Restart the dead-reckoning budget only after a broad grid
                # agrees with the tracked pose. Never guess a whole-cell jump.
                if grid[2]>=16 and delta<step*.22:
                    self.origin=validate(candidate,img.shape)
                    self.travel=0
        center=validate(candidate,img.shape)
        motion=np.median(np.linalg.norm(a-b,axis=1))
        if motion>.22 or abs(scale-1)>.001 or motion_reset:
            travel=self.travel+motion/h
            if travel>1.35 or np.linalg.norm(center-self.origin)>18:raise ValueError('需重新确认坐标')
            self.travel=travel
            self.ref=now
            self.M=candidate
            if inliers.mean()>.78 and self.travel<.85:
                self.memory.remember(now,candidate,center)
        return self.M

