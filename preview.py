"""In-window preview. Always use the frame paired with the tracking result."""
from time import monotonic
import cv2 as cv
from PIL import Image,ImageTk
import numpy as np
import blueprint as bp
from coast import visible_edges
from coordinates import grid_lines

def render(img,M,groups,edges,grid,opacity,brush_radius=None,*,chart=False):
    h,w=img.shape[:2]
    k=min(507/w,420/h)
    size=(max(1,round(w*k)),max(1,round(h*k)))
    frame=np.full((size[1],size[0],3),(67,58,29),np.uint8) if chart else cv.resize(img,size,interpolation=cv.INTER_AREA)
    if M is None:return frame
    scale=np.array(size)/[w,h]
    layer=frame.copy()
    for color,quad,fill in bp.polygons(groups,M,img.shape,brush_radius):
        pts=np.rint(quad*scale).astype(np.int32)
        bgr=tuple(bytes.fromhex(color[1:])[::-1])
        if fill or chart:
            cv.fillConvexPoly(layer,pts,bgr)
        cv.polylines(layer,[pts],True,bgr,1,cv.LINE_AA)
    if grid:
        for a,b,major,_,_ in grid_lines(M,w,h):
            p,q=np.rint(np.array([a,b])*scale).astype(np.int32)
            cv.line(layer,p,q,(222,249,208) if major else (163,190,173),1,cv.LINE_AA)
    if edges is not None:
        segs=np.rint(visible_edges(edges,M,w,h)*scale).astype(np.int32)
        for color,width in [((63,52,23),2),((114,235,255),1)]:
            for p,q in segs:cv.line(layer,p,q,color,width,cv.LINE_AA)
    return cv.addWeighted(frame,1-opacity,layer,opacity,0)

class Preview:
    def __init__(self,app,canvas):
        self.app=app
        self.canvas=canvas
        self.active=False
        self.clear()

    def clear(self):
        self.canvas.delete('all')
        self.photo=None
        self.next=0
        if self.active:self.app.readout.set("等待画面")

    def switch(self,active):
        self.active=active
        self.clear()
        if active:
            self.canvas.place(x=16,y=45,width=507,height=420)
            self.update()
        else:self.canvas.place_forget()

    def note(self,text):
        self.clear()
        self.canvas.create_text(253,210,text=text,fill='#79e6c2',justify='center',
                                font=('Microsoft YaHei UI',-15),width=460)

    def update(self):
        a=self.app
        now=monotonic()
        if not self.active or now<self.next:return
        if not a.feed:
            self.note('请先导入图纸，再选择右侧定位方式' if not a.plan else '点右侧九宫格或「自动识别并投影」开始预览')
            return
        item=a.feed.latest
        if not item or now-item[0]>.65:
            self.note('等待游戏画面，请恢复游戏窗口')
            return
        _,img=item
        M=None
        status='等待定位'
        if a.stream:
            pair=a.stream.result
            if pair and now-pair[0]<=.65 and not pair[3] and pair[2] is not None:
                _,img,M,_=pair
                status='已对齐'
            else:status='等待跟踪'
        if a.hidden:
            M=None
            status='投影已隐藏'
        frame=render(img,M,a.groups,a.edges if a.coast.get() else None,
                     a.grid.get(),1-float(a.slider.get())/100,a.brush_radius)
        self.canvas.delete('all')
        self.photo=ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(frame,cv.COLOR_BGR2RGB)))
        self.canvas.create_image(253,210,image=self.photo)
        if frame.shape[0]<=346:
            label=a.caption if M is not None else ("原始画面" if a.hidden else "切回游戏停稳，等待定位" if not a.stream else "正在找回位置，暂不显示标记")
            self.canvas.create_text(253,399,text=label,fill="#79e6c2",font=("Microsoft YaHei UI",-13))
        a.readout.set(status+'  ·  '+str(img.shape[1])+' × '+str(img.shape[0]))
        self.next=now+.125
