"""Plaza. The orange placement rectangle joins centres of the outer tiles."""
import numpy as np
import cv2 as cv
from lattice import project

def locate(img):
    h,w=img.shape[:2]
    size=h/1080
    hsv=cv.cvtColor(img,cv.COLOR_BGR2HSV)
    mask=cv.inRange(hsv,(4,55,75),(18,240,255))
    if not .001<cv.countNonZero(mask)/(w*h)<.20:return
    # Long, narrow sides give the projective depth gradient even with the
    # northern building or southern flower completely outside the viewport.
    lines=cv.HoughLinesP(mask,1,np.pi/720,max(45,int(95*size)),
                         minLineLength=h*.30,maxLineGap=h*.042)
    if lines is None:return
    y,x=np.nonzero(mask)
    x=(x-w/2)/size
    y=(y-h/2)/size
    sides=[]
    for a,b,u,v in lines.reshape(-1,4)[:35]:
        if abs(v-b)<.31*h or abs(u-a)>.095*abs(v-b):continue
        m=(u-a)/(v-b)
        intercept=(a-w/2-m*(b-h/2))/size
        if any(abs(intercept-k)<10 for k,_,_ in sides):continue
        for radius in (5,2.3):
            sel=abs(x-m*y-intercept)<radius
            if sel.sum()<210*size:break
            m,intercept=np.polyfit(y[sel],x[sel],1)
        else:
            if np.unique(np.rint(y[sel])).size>340*min(1,size):
                sides.append((intercept,m,np.percentile(y[sel],[1,99])))
    for l,ml,yl in sides:
        for r,mr,yr in sides:
            if not 1200<r-l<1290:continue
            g=(mr-ml)/(r-l)
            turn=ml-g*l
            if not .000018<g<.000085 or abs(turn)>.065:continue
            focal=1975.
            cos=1/np.hypot(1,focal*g)
            pitch=(r-l)/20/np.hypot(1,cos*turn)
            # Rectified horizontal and vertical border coordinates.
            X=(x-turn*y)/(1+g*y)
            Y=(y+turn*cos*cos*x)/(1+g*y)
            left,right=(X-l)/pitch,(r-X)/pitch
            for row,index in [(64,0),(91,1)]:
                ends=np.array([yl[index],yr[index]])
                if row==64 and min(ends)<-490:continue
                if row==91 and max(ends)>500:continue
                near=(left>.08)&(right>.08)&(abs(Y-ends.mean())<48)
                if row==91:near&=np.minimum(left,right)<1.5
                if near.sum()<60:continue
                bins=np.bincount(np.rint(Y[near]+700).astype(int))
                border=np.convolve(bins,np.ones(5),'same').argmax()-700
                good=near&(abs(Y-border)<3)
                if good.sum()<(450 if row==64 else 70)*size**2:continue
                if np.ptp(X[good])<(970 if row==64 else 1100):continue
                border=np.median(Y[good])
                normal=np.array([[1,-turn,0],[turn*cos*cos,1,0],[0,g,1.]])
                to_grid=np.array([[1/(r-l)*20,0,79-l*20/(r-l)],
                    [0,20/(cos*(r-l)),row-border*20/(cos*(r-l))],[0,0,1]])
                local=np.linalg.inv(to_grid@normal)
                screen=np.array([[size,0,w/2],[0,size,h/2],[0,0,1.]])
                top=screen@local
                if row==91:
                    # Photometric check only: the mosaic sits below the white grid.
                    t=np.arange(80)*np.pi/40
                    def ring(radius,gold):
                        uv=project(top,np.array([89.,81.25])+radius*np.column_stack((np.cos(t),np.sin(t))))
                        a,b=np.rint(uv).astype(int).T
                        ok=(a>=0)&(a<w)&(b>=0)&(b<h)
                        if ok.sum()<45:return 0.
                        hue,sat,_=hsv[b[ok],a[ok]].T
                        return np.mean(((hue>10)&(hue<32)&(sat>80)) if gold else ((hue>30)&(hue<111)&(sat>38)))
                    if ring(.74,True)<.35 or ring(1.96,True)<.4 or ring(4.,False)<.55:continue
                # Remove one elevation step from the measured plaza plane.
                ground=top.copy()
                ground[:,2]+=pitch*cos/focal*(screen@np.array([0.,g*focal*focal,1.]))
                return ground,row

AUTO='自动识别'
CENTER='友邻中心'
REGIONS=(('西北角','北岸','东北角'),('西岸',CENTER,'东岸'),('西南角','南岸','东南角'))

def start_match(img,edges,region=AUTO):
    from shore_lock import match
    if region in (AUTO,CENTER):
        result=locate(img)
        if result is not None:
            H,row=result
            return H,0,row
        if region==CENTER:
            from coordinates import grid_scan,flower_candidate,bind
            grid=grid_scan(img)
            point=flower_candidate(img,grid)
            if point is None:raise ValueError('请露出橙框两侧及上沿，或广场花心和白格')
            return bind(grid,point,img.shape,raised=True),0,grid[1]
    if region.endswith('岸'):
        # Overlap at the turns. Only restrict the initial search, never tracking.
        x,y=edges[:,:2].T
        band={'北岸':y<=10,'南岸':y>=120,'西岸':x<=19,'东岸':x>=150}
        return match(img,edges[band[region]])
    from island_corners import recognize
    from shore_survey import strokes
    raw=[]
    strokes(img,isolated=raw)
    corner=recognize(img,edges,raw,only=None if region==AUTO else region)
    if corner is not None:
        H,name,n=corner
        return H,n,name
    if region!=AUTO:raise ValueError('请露出岛角两侧黄线和连接台阶')
    return match(img,edges)
