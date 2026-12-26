import cv2 as cv
from time import monotonic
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
        self.manual_hold=False
        self.rest_frames=0
        self.return_notice=0
        self.locked=False
        self.shore_edges=None
        self.shore_pending=None

        self.dash_pending=None
        self.dash_axes=np.zeros(2,bool)
        self.dash_fixes=0
        self.absolute_pending=None
        self.level_pending=None
        self.shore_status=''
        self.corner_pending=self.plaza_pending=None
        self.white_anchor=None
        self.white_pending=None
        self.white_active=False
        self.white_notice=0
        self.plaza_pool=self.plaza_job=None
        self.plaza_retry=0

    def commit_drag(self,img,frozen,offset):
        # Compare several points, so a zoom about the center also invalidates a draft.
        h,w=img.shape[:2]
        probes=np.array([[.15*w,.15*h],[w/2,h/2],[.85*w,.85*h]])
        xy=project(np.linalg.inv(frozen),probes)
        if np.max(np.linalg.norm(project(np.linalg.inv(self.M),probes)-xy,axis=1))>.14:
            raise ValueError('镜头或定位已变，请取消后重新拖动')
        delta=np.asarray(offset,float)
        if delta.shape!=(2,) or not np.all(delta==np.rint(delta)) or max(abs(delta))>3:
            raise ValueError('每次最多调整 3 格')
        corrected=translate(self.M,delta)
        center=validate(corrected,img.shape)
        ref=gray(img)
        memory=Landmarks()
        memory.remember(ref,corrected,center)
        # Replace stale local coordinates, retaining separate stops on this trip.
        memory.fixed=tuple(f for f in self.memory.fixed
                           if min(np.linalg.norm(f[0]-c) for c in (center,xy[1]))>=4)
        saved=bool(memory.frames)
        if saved:memory.fixed=(*memory.fixed[-31:],memory.frames[0])
        self.clear_pending()
        self.memory=memory
        self.M,self.origin,self.ref=corrected,center,ref
        self.anchor=(ref,corrected.copy())
        self.travel=self.since_grid=0
        self.dash_axes[:]=False
        self.shore_pending=None
        self.white_notice=self.return_notice=0
        self.manual_hold=True
        self.last_fix='手动对齐'
        return corrected,saved

    def commit_brush(self,img,pose):
        # Manual snapping may change the water footprint, never a coast axis.
        if self.shore_edges is not None and self.locked:
            import coast
            if len(coast.visible_edges(self.shore_edges,self.M,img.shape[1],img.shape[0]))>=6:
                from shore_survey import strokes
                from shore_lock import ledge_offset,align_dashes
                raw=[]
                strokes(img,isolated=raw)
                axes=np.zeros(2,bool)
                align_dashes(self.M,self.shore_edges,*raw,trusted=axes,local=True)
                if axes.any() or ledge_offset(self.M,self.shore_edges,raw,img) is not None:
                    self.since_grid=10
                    return self.M
        center=validate(pose,img.shape)
        ref=gray(img)
        memory=Landmarks()
        memory.remember(ref,pose,center)
        self.clear_pending()
        self.ref,self.M,self.origin=ref,pose,center
        self.anchor=(ref,pose.copy())
        self.memory=memory
        self.travel=self.since_grid=0
        self.shore_pending=None
        self.last_fix='笔刷校准'
        return pose

    def white_fix(self,img,pose):
        # Away from the shore, a one-cell cursor disambiguates full and
        # half-grid crosses. Never infer a whole tile from repeating lines.
        from brush import measure
        prior,self.white_pending=self.white_pending,None
        try:
            pixel,q,_=measure(img,pose)
        except ValueError:
            return
        delta=q-np.rint(q)
        if np.max(abs(delta))>.45:return pose,False
        if self.white_anchor is not None and np.linalg.norm(delta)<.04:return pose,False
        if prior is None or np.linalg.norm(pixel-prior[0])>2 or np.linalg.norm(delta-prior[1])>.035:
            self.white_pending=(pixel,delta)
            return pose,False
        cell=np.rint(q)
        corrected=translate(pose,(delta+prior[1])*.5)
        if self.white_anchor is None:
            self.white_anchor=(cell,pixel)
            if np.linalg.norm(delta)<.04:return pose,False
        else:
            # Fit a small similarity in tile space, keeping camera perspective.
            old,point=self.white_anchor
            v=cell-old
            if np.linalg.norm(v)>=12:
                origin=project(np.linalg.inv(pose),[point])[0]
                u=q-origin
                a=(u@v)/(v@v)
                b=(u[1]*v[0]-u[0]*v[1])/(v@v)
                if abs(a-1)>.019 or abs(b)>.012:return pose,False
                T=np.array([[a,-b,0],[b,a,0],[0,0,1.]])
                T[:2,2]=origin-T[:2,:2]@old
                corrected=pose@T
        self.origin=validate(corrected,img.shape)
        self.travel=0
        self.last_fix='平地白格校准'
        self.white_active=True
        self.white_notice=monotonic()+2
        return corrected,True

    def clear_pending(self):
        self.manual_hold=False
        self.rest_frames=0
        self.memory.return_pending=None
        self.white_anchor=None
        self.white_pending=None
        self.white_active=False
        if self.plaza_job is not None:
            self.plaza_job.cancel()
            self.plaza_job=None
        self.plaza_retry=0
        self.level_pending=self.absolute_pending=self.dash_pending=None
        self.corner_pending=self.plaza_pending=None
        self.shore_status=''

    def plaza_fix(self,img,pose):
        from plaza import locate
        # The initial alignment was already verified on two distinct frames.
        # A still camera must not keep replacing that pose with noisy fits.
        if self.shore_status=='友邻中心已锁定':return pose,False
        if self.plaza_pool is None:
            result=locate(img)
        elif self.plaza_job is None:
            if monotonic()<self.plaza_retry:return
            self.plaza_job=self.plaza_pool.submit(locate,img)
            return pose,False
        elif not self.plaza_job.done():
            return pose,False
        else:
            job,self.plaza_job=self.plaza_job,None
            result=job.result()
        prior=self.plaza_pending
        self.plaza_pending=None
        if result is None:
            self.plaza_retry=monotonic()+1
            self.shore_status=''
            return
        target,row=result
        center=validate(target,img.shape)
        points=[[79,row],[99,row],[89,row+(7 if row==64 else -7)]]
        predicted=project(target,points)
        def error(M):
            return np.max(np.linalg.norm(project(M,points)-predicted,axis=1))
        if prior is None or error(prior)>img.shape[0]*.003:
            self.plaza_pending=target
            self.shore_status='友邻中心复核中'
            return pose,False
        self.shore_status='友邻中心已锁定'
        self.last_fix='友邻中心定位'
        self.travel=0
        self.origin=center
        return (target,True) if error(pose)>img.shape[0]*.0015 else (pose,False)
    def corner_fix(self,img,pose,raw):
        from island_corners import recognize
        prior=self.corner_pending
        self.corner_pending=None
        h,w=img.shape[:2]
        center=validate(pose,img.shape)
        pitch=np.linalg.norm(project(pose,[center+[1,0]])[0]-[w/2,h/2])
        hit=recognize(img,self.shore_edges,raw,pitch)
        if hit is None:return
        target,name,_=hit
        origin=validate(target,img.shape)
        probes=origin+np.float32([[0,0],[6,0],[0,6]])
        def error(M):
            return np.max(np.linalg.norm(project(M,probes)-project(target,probes),axis=1))
        self.dash_axes[:]=True
        self.level_pending=self.absolute_pending=self.dash_pending=self.shore_pending=None
        change=error(pose)>.03*pitch
        if change or self.shore_status!=name+'已锁定':
            if prior is None or prior[0]!=name or error(prior[1])>.065*pitch:
                self.corner_pending=name,target
                self.shore_status=name+'复核中'
                return pose,False
        self.shore_status=name+'已锁定'
        self.last_fix=name+'黄线定位'
        self.travel=0
        self.origin=origin
        return (target,True) if change else (pose,False)

    def refine_shore(self,img,pose,*,moving=False):
        """Two consistent local observations. No scaling or single-line sliding."""
        import coast,shore_lock
        from shore_survey import strokes
        h,w=img.shape[:2]
        previous=self.dash_pending
        self.dash_pending=None
        self.dash_axes[:]=False
        was_locked=self.shore_status=='黄线已锁定'
        if self.shore_edges is None:return pose,False
        isolated=[]
        mask,a,b=strokes(img,isolated=isolated)
        if moving:
            self.shore_status=''
            return self.local_shore(img,pose,isolated,previous)
        if self.locked:
            fix=self.corner_fix(img,pose,isolated)
            if fix is not None:return fix
        self.shore_status=''
        level_prior=self.level_pending
        self.level_pending=None
        if self.locked:
            level=shore_lock.level_coast(img,pose,self.shore_edges,isolated)
            if level is not None:
                self.dash_axes[:]=True
                self.absolute_pending=None
                probes=project(np.linalg.inv(level),[[0,0],[w,0],[0,h],[w,h]])
                if level_prior is None or np.max(np.linalg.norm(
                        project(level_prior,probes)-project(level,probes),axis=1))>h*.003:
                    self.level_pending=level
                    self.shore_status='黄线方向复核中'
                    return pose,False
                self.origin=validate(level,img.shape)
                self.travel=0
                self.dash_fixes+=1
                self.last_fix=self.shore_status='黄线方向已校正'
                return level,True
        absolute=shore_lock.absolute_offset(img,pose,self.shore_edges,mask,isolated)
        prior=self.absolute_pending
        self.absolute_pending=None
        if absolute is not None:
            self.dash_axes[:]=True
            self.dash_pending=None
            if was_locked and np.linalg.norm(absolute)<.018:
                self.shore_status='黄线已锁定'
                return pose,False
            if prior is None or np.linalg.norm(absolute-prior)>.045:
                self.absolute_pending=absolute
                self.shore_status='黄线复核中'
                return pose,False
            self.shore_status='黄线已锁定'
            delta=(absolute+prior)*.5
            corrected=translate(pose,delta) if np.linalg.norm(delta)>.018 else pose
            self.origin=validate(corrected,img.shape)
            self.travel=0
            if corrected is not pose:
                self.dash_fixes+=1
                self.last_fix='全岛黄线校准'
            return corrected,corrected is not pose
        if len(coast.visible_edges(self.shore_edges,pose,w,h))<6:return pose,False
        step=shore_lock.whole_step(pose,self.shore_edges,a,b)
        whole=step is not None
        if not whole:
            step=shore_lock.terrace_offset(img,pose,self.shore_edges,*isolated)
        if step is not None:
            # White grid phase cannot distinguish adjacent rows. Require the
            # same distinctive shore sequence twice before moving all layers.
            if previous is None or np.linalg.norm(previous-step)>.022:
                self.dash_pending=step
                return pose,False
            corrected=translate(pose,(previous+step)*.5)
            self.origin=validate(corrected,img.shape)
            self.travel=0
            self.dash_axes[:]=True
            self.dash_fixes+=1
            self.last_fix='海岸整格纠偏' if whole else '海岸拐角纠偏'
            self.shore_status=self.last_fix
            return corrected,True
        return self.local_shore(img,pose,isolated,previous)

    def local_shore(self,img,pose,isolated,previous):
        import shore_lock
        ledge=shore_lock.ledge_offset(pose,self.shore_edges,isolated,img)
        if ledge is not None:
            self.dash_axes[:]=True
            refined=translate(pose,ledge)
        else:
            refined=shore_lock.align_dashes(pose,self.shore_edges,*isolated,trusted=self.dash_axes,local=True)
        delta=validate(pose,img.shape)-validate(refined,img.shape)
        if self.dash_axes.any():
            self.shore_status='黄线局部对齐' if self.dash_axes.all() else ('黄线锁定左右' if self.dash_axes[0] else '黄线锁定上下')
        if np.linalg.norm(delta)<.024:return pose,False
        if previous is None or np.linalg.norm(delta-previous)>.022:
            self.dash_pending=delta
            return pose,False
        self.dash_fixes+=1
        return translate(pose,(previous+delta)*.5),True

    def fixed_pose(self,pose):
        if not self.locked:return pose
        h,w=self.shape[:2]
        center=validate(pose,self.shape)
        fixed=translate(self.M,validate(self.M,self.shape)-center)
        probes=project(np.linalg.inv(pose),[[.2*w,.2*h],[.8*w,.2*h],[.5*w,.8*h]])
        delta=np.linalg.norm(project(fixed,probes)-project(pose,probes),axis=1)
        if delta.max()>w*.006:raise ValueError('缩放已锁，请恢复原视角')
        return fixed

    def revisit(self,now):
        """Recover integer cell identity without undoing current sub-cell alignment."""
        center=validate(self.M,self.shape)
        target=self.memory.search(now,True,center)
        if target is None:
            if self.rest_frames==8 and self.memory.return_pending is None:
                self.memory.pin(now,self.M,center)
            return self.M
        delta=center-validate(target,self.shape)
        cells=np.rint(delta)
        if np.max(abs(delta-cells))>.24 or np.max(abs(cells))>2:return self.M
        # A long straight coast constrains only its perpendicular axis.
        cells[self.dash_axes]=0
        if not cells.any():return self.M
        corrected=translate(self.M,cells)
        self.origin=validate(corrected,self.shape)
        self.M,self.ref=corrected,now
        self.travel=self.since_grid=0
        self.white_anchor=self.white_pending=None
        self.memory.hits+=1
        self.last_fix='地标整格复位'
        self.return_notice=monotonic()+3
        return corrected

    def from_map(self,img,now):
        pose=self.memory.search(now)
        if pose is None:raise ValueError('等待地标连续匹配')
        pose=self.fixed_pose(pose)
        center=validate(pose,img.shape)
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
        self.clear_pending()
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
            from plaza import start_match
            try:
                pose=self.fixed_pose(start_match(img,self.shore_edges)[0])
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
            self.memory.pending=None
            if self.locked and not self.manual_hold and self.rest_frames in (7,8):
                if self.dash_axes.all() or self.shore_status=='友邻中心已锁定':
                    if self.rest_frames==8:self.memory.pin(now,result,validate(result,img.shape))
                else:
                    try:return self.revisit(now)
                    except ValueError:return result
            return result
        except ValueError as exc:
            self.clear_pending()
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
        seed=pan_seed(self.ref,now)
        try:
            a,b,fit,fast=self.flow(now,p,seed)
        except ValueError:
            if not self.locked:raise
            # A bright grid can monopolize the global corner threshold.
            points=[]
            for row in np.linspace(.15,.62,5):
                for col in np.linspace(.09,.79,7):
                    x,y=int(w*col),int(h*row)
                    tile=self.ref[y:y+int(.12*h),x:x+int(.12*w)]
                    if tile.std()<2:continue
                    corners=cv.goodFeaturesToTrack(tile,8,.025,8)
                    if corners is not None:points.append(corners+np.float32([x,y]))
            if not points:raise
            a,b,fit,fast=self.flow(now,np.concatenate(points),seed)
        candidate,inliers,scale=fit
        motion_reset=False
        self.since_grid+=1
        still=np.median(np.linalg.norm(a-b,axis=1))<=.22
        near=False
        if self.locked and self.shore_edges is not None:
            import coast
            near=len(coast.visible_edges(self.shore_edges,candidate,2*w,2*h))>=6
        if not still or abs(scale-1)>.001:
            prior=self.dash_pending
            self.clear_pending()
            if near and abs(scale-1)<=.001 and prior is not None and np.linalg.norm(prior)<.4:
                self.dash_pending=prior
        else:
            self.rest_frames+=1
        if self.manual_hold:return self.M
        if not near:self.dash_axes[:]=False
        pending=any(x is not None for x in (self.white_pending,self.corner_pending,self.plaza_pending,self.dash_pending,
                                            self.level_pending,self.absolute_pending))
        if pending or ((near or (still and self.locked)) and self.since_grid>=5) or abs(scale-1)>.008 or self.since_grid>=10 or (self.since_grid>=4 and self.travel>.6) or (fast and np.linalg.norm(seed)>h*.12):
            self.since_grid=0
            priority=False
            if near and not still:
                candidate,motion_reset=self.refine_shore(img,candidate,moving=True)
                priority=motion_reset or self.dash_axes.any() or self.dash_pending is not None
            elif still and self.locked and self.shore_edges is not None:
                pos=validate(candidate,img.shape)
                if np.all(abs(pos-[89,78])<[18,24]):
                    fix=self.plaza_fix(img,candidate)
                    if fix is not None:
                        candidate,motion_reset=fix
                        priority=True
                elif near or pos[0]<40 or pos[0]>128 or pos[1]<24 or pos[1]>104 or pending:
                    candidate,motion_reset=self.refine_shore(img,candidate)
                    priority=motion_reset or self.dash_axes.any() or self.dash_pending is not None
            # A plaza lock gives the absolute address, not a permanent veto
            # on ground measurements outside the raised plaza.
            plaza_locked=self.shore_status=='友邻中心已锁定'
            if still and self.locked and not near and not motion_reset and (not priority or plaza_locked):
                priority=self.white_active
                fix=self.white_fix(img,candidate)
                if fix is not None:
                    candidate,motion_reset=fix
                    priority=True
            else:
                self.white_anchor=None
                self.white_pending=None
            grid=None if priority else (locked_grid(img,candidate) if self.locked else lattice(img,candidate))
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
        if motion_reset or any(v is not None for v in (self.dash_pending,self.corner_pending,
                self.plaza_pending,self.plaza_job,self.white_pending,self.level_pending,self.absolute_pending)):
            self.rest_frames=0
            self.memory.return_pending=None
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

    def flow(self,now,p,seed):
        h,w=now.shape
        fail=ValueError('跟踪丢失，投影已隐藏')
        if p is None or len(p)<15:raise fail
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
        return a,b,fit,fast
