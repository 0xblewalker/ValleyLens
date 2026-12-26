"""Bounded, in-memory map of keypoints. Never serializes pixels or descriptors."""
import cv2 as cv
import numpy as np
from ground import fit_motion,spread
from lattice import project

class Landmarks:
    def __init__(self,capacity=32):
        self.frames=[]
        self.fixed=()
        self.return_pending=None
        self.capacity=capacity
        self.next_try=0
        self.pending=None
        self.hits=0

    def __len__(self):
        return len(self.frames)

    @staticmethod
    def features(image):
        h,w=image.shape
        roi=np.zeros_like(image)
        roi[int(.14*h):int(.84*h),int(.09*w):int(.91*w)]=255
        pts,desc=cv.ORB_create(nfeatures=800,nlevels=5,fastThreshold=10).detectAndCompute(image,roi)
        if desc is None or len(pts)<35:return
        xy=np.float32([p.pt for p in pts])
        if spread(xy,image.shape)<.07:return
        return xy,desc

    def remember(self,image,M,center):
        if self.next_try>0:
            self.next_try-=1
            return
        if any(np.linalg.norm(center-p)<4.5 for p,*_ in self.frames):return
        self.next_try=5
        data=self.features(image)
        if data is None:return
        if len(self.frames)>=self.capacity:self.frames.pop(1)
        self.frames.append((center.copy(),M.copy(),*data))

    def pin(self,image,M,center):
        """Keep the first settled view in each neighbourhood, not the latest drift."""
        if any(np.linalg.norm(center-p)<4 for p,*_ in self.fixed):return
        data=self.features(image)
        if data is None:return
        if len(self.fixed)>=32:self.fixed=self.fixed[:1]+self.fixed[2:]
        self.fixed+=((center.copy(),M.copy(),*data),)

    def search(self,image,fixed_only=False,near=None):
        # Keep the stricter return check separate from loss recovery.
        frames=self.fixed if fixed_only else self.frames
        if fixed_only and near is not None:
            frames=tuple(f for f in frames if np.linalg.norm(f[0]-near)<10)
        if fixed_only:
            prior,self.return_pending=self.return_pending,None
        if not frames:return
        data=self.features(image)
        if data is None:
            self.pending=None
            return
        xy,desc=data
        matcher=cv.BFMatcher(cv.NORM_HAMMING)
        shortlist=[]
        for index,(_,M,pts,saved) in enumerate(frames):
            pairs=[m for m,n in matcher.knnMatch(desc,saved,k=2)
                   if m.distance<58 and m.distance<.77*n.distance]
            if len(pairs)>=18:shortlist.append((len(pairs),index,pairs))
        candidates=[]
        h,w=image.shape
        for _,index,pairs in sorted(shortlist,reverse=True)[:5]:
            _,M,pts,saved=frames[index]
            back=matcher.match(saved,desc)
            valid=[m for m in pairs if back[m.trainIdx].trainIdx==m.queryIdx]
            if len(valid)<18:continue
            a=pts[[m.trainIdx for m in valid]]
            b=xy[[m.queryIdx for m in valid]]
            fit=fit_motion(M,a,b,image.shape,2.3)
            if fit is None:continue
            pose,ok,scale=fit
            if ok.sum()<18 or ok.mean()<.68 or not .81<scale<1.21:continue
            used=b[ok]
            if spread(used,image.shape)<.07:continue
            if fixed_only:
                if ok.sum()<32 or ok.mean()<.8 or abs(scale-1)>.018:continue
                if spread(used,image.shape)<.12:continue
                if len(np.unique(np.floor(used/[w,h]*[6,5]),axis=0))<8:continue
            bins=np.floor(used/[w,h]*[5,4]).astype(int)
            if len(np.unique(bins,axis=0))<5:continue
            center=project(np.linalg.inv(pose),[[w,h]])[0]
            candidates.append((int(ok.sum()),center,pose))
        if not candidates:
            self.pending=None
            return
        candidates.sort(key=lambda item:-item[0])
        count,center,pose=candidates[0]
        if any(n>=count*.68 and np.linalg.norm(c-center)>.48 for n,c,_ in candidates[1:]):
            self.pending=None
            return
        # Require two consecutive, consistent matches before jumping.
        if fixed_only:
            self.return_pending=center
            if prior is None or np.linalg.norm(prior-center)>.08:return
            return pose
        prev=self.pending
        self.pending=center
        if prev is None or np.linalg.norm(prev-center)>.27:return
        return pose

