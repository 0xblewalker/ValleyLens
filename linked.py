"""Paired game and chart views, both sampled from a single tracker result."""
from time import monotonic
import tkinter as tk
import numpy as np
import cv2 as cv
from PIL import Image,ImageTk
from studio import Key,chart,BG,PANEL,MINT,INK,GOLD,MUTED,FONT
from lattice import project
from ground import translate
from preview import render
import blueprint as bp


def footprint(M,shape):
    h,w=shape[:2]
    return project(np.linalg.inv(M),[[0,0],[w,0],[w,h],[0,h]])


def drag_cells(M,src,dst):
    a,b=project(np.linalg.inv(M),[src,dst])
    return np.rint(b-a).astype(int)


class Linked:
    def __init__(self,app):
        self.app=app
        self.win=w=tk.Toplevel(app.root)
        w.title('谷地投影  /  联动预览')
        w.configure(bg=BG)
        w.resizable(False,False)
        w.geometry('1062x566')
        w.protocol('WM_DELETE_WINDOW',self.close)
        self.live=self.draft=self.start=self.future=None
        self.offset=np.zeros(2,int)
        self.cursor=None
        self.photos=[]
        self.message=tk.StringVar(value='切回游戏，露出海岸或友邻中心，等待首次定位。')
        self.state=tk.StringVar(value='等待定位')
        self.position=tk.StringVar()
        self.change=tk.StringVar()
        def label(x,y,txt,color=INK,size=14,width=480):
            opt={'text':txt} if isinstance(txt,str) else {'textvariable':txt}
            tk.Label(w,**opt,bg=BG,fg=color,font=(FONT,-size,'bold'),anchor='w').place(x=x,y=y,width=width)
        label(16,12,'游戏预览',INK,16,150)
        label(147,14,self.state,MINT,13,242)
        self.pin_key=tk.Checkbutton(w,text='窗口置顶',variable=app.pin_preview,
                    command=self.set_pin,bg=BG,fg=MINT,selectcolor=PANEL,
                    activebackground=BG,activeforeground=GOLD,cursor='hand2',
                    font=(FONT,-13,'bold'),highlightthickness=0)
        self.pin_key.place(x=405,y=9,width=114,height=29)
        self.set_pin()
        label(539,12,'同步图纸',INK,16,150)
        label(696,14,self.position,MUTED,13,350)
        self.panes=[]
        for x in (16,539):
            c=tk.Canvas(w,bg='#102632',highlightthickness=0,cursor='fleur')
            c.place(x=x,y=46,width=507,height=319)
            c.bind('<Motion>',self.hover)
            c.bind('<Leave>',lambda e:self.hover(None))
            c.bind('<Button-1>',self.press)
            c.bind('<B1-Motion>',self.move)
            c.bind('<ButtonRelease-1>',self.release)
            self.panes.append(c)
        self.mini=tk.Canvas(w,bg=PANEL,highlightthickness=0)
        self.mini.place(x=16,y=387,width=192,height=159)
        base=chart(app.edges,bp.layers(app.plan,'全岛分色',0),raw=True)
        self.overview=ImageTk.PhotoImage(Image.fromarray(base).resize((192,159),Image.Resampling.BOX))
        self.mini.create_image(0,0,image=self.overview,anchor='nw')
        label(230,387,self.message,MINT,15,810)
        label(230,420,'拖动任一画面中的图纸，或按方向键逐格微调。每次最多 3 格，确认后才更新游戏投影。',MUTED,13,812)
        label(230,459,self.change,GOLD,14,330)
        for i,(key,title,d) in enumerate([('Left','←',(-1,0)),('Up','↑',(0,-1)),('Down','↓',(0,1)),('Right','→',(1,0))]):
            Key(w,230+49*i,501,44,36,title,lambda v=d:self.nudge(v))
            w.bind('<'+key+'>',lambda e,v=d:self.nudge(v))
        if app.island=='tafa':
            Key(w,831,449,214,36,'修订塔法黄线',self.edit_shore)
        self.freeze_key=Key(w,557,499,132,40,'拖动校准',self.freeze)
        self.cancel_key=Key(w,701,499,118,40,'取消调整',self.cancel)
        self.apply_key=Key(w,831,499,214,40,'确认并跟随',self.apply,True)
        w.bind('<Escape>',lambda e:self.cancel())
        self.controls()
        self.timer=w.after(0,self.tick)

    def edit_shore(self):
        from local_shore import editor
        if self.future or self.offset.any():
            self.message.set('请先确认或取消图纸调整，再修订黄线。')
            return
        editor(self,self.draft or self.live)

    def set_pin(self):
        self.win.attributes('-topmost',self.app.pin_preview.get())
        self.raised_at=0

    def keep_above_game(self):
        from screen import raise_preview
        a=self.app
        if not a.pin_preview.get() or not a.feed:return
        now=monotonic()
        if now-self.raised_at<.4 and self.raised_at>=a.glass.raised_at:return
        if raise_preview(self.win,a.feed.hwnd):self.raised_at=now

    def controls(self):
        editable=self.draft is not None and self.future is None
        self.apply_key.configure(state='normal' if editable else 'disabled')
        self.cancel_key.configure(state='normal' if editable else 'disabled')
        self.freeze_key.configure(state='normal' if self.draft is None else 'disabled')

    def close(self):
        if self.future:self.future.cancel()
        self.win.after_cancel(self.timer)
        self.app.linked=None
        self.win.destroy()

    def cancel(self):
        if self.future:return
        self.draft=self.start=None
        self.offset[:]=0
        self.message.set('已恢复同步跟随，未修改投影。')
        self.controls()
        self.draw()

    def freeze(self):
        if self.future:return False
        if self.draft is not None:return True
        if self.live is None or monotonic()-self.live[0]>.75:
            self.message.set('还没有稳定定位，请先切回游戏停稳。')
            return False
        self.draft=self.live
        self.message.set('画面已暂停。对照河道或平地拐角，把左侧标记拖到对应位置。')
        self.controls()
        self.draw()
        return True

    def hover(self,e):
        self.cursor=None if e is None else (e.x,e.y)
        self.highlight()

    def highlight(self):
        for c in self.panes:c.delete('cell')
        pair=self.draft or self.live
        if pair is None or self.cursor is None:return
        x,y,w,h=self.box
        u,v=self.cursor
        if not (x<=u<x+w and y<=v<y+h):return
        scale=np.array([w,h])/pair[1].shape[1::-1]
        M=translate(pair[2],self.offset)
        ij=np.floor(project(np.linalg.inv(M),[[(u-x)/scale[0],(v-y)/scale[1]]])[0]+.5).astype(int)
        i,j=ij
        if not (0<=i<bp.W and 0<=j<bp.H):return
        corners=ij+np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])
        outline=project(M,corners)*scale+[x,y]
        for c in self.panes:
            c.create_polygon(*outline.flatten().tolist(),outline=GOLD,width=2,fill='',tags='cell')
            left,top=np.clip([u+13,v-34],[0,0],[398,294])
            c.create_rectangle(left,top,left+108,top+24,fill=BG,outline='',tags='cell')
            c.create_text(left+54,top+12,text=f'X{i}   Y{j}',fill=GOLD,font=('Consolas',-13,'bold'),tags='cell')

    def pixel(self,e):
        x,y,w,h=self.box
        return (np.array([e.x-x,e.y-y])/[w,h])*self.draft[1].shape[1::-1]

    def press(self,e):
        if not self.freeze():return
        x,y,w,h=self.box
        if x<=e.x<x+w and y<=e.y<y+h:self.start=(self.pixel(e),self.offset.copy())

    def move(self,e):
        if self.start is None or self.future:return
        self.cursor=(e.x,e.y)
        src,old=self.start
        self.set_offset(old+drag_cells(self.draft[2],src,self.pixel(e)))

    def release(self,e):
        self.move(e)
        self.start=None

    def set_offset(self,offset):
        value=np.clip(offset,-3,3)
        if not np.array_equal(value,self.offset):
            self.offset=value
            self.draw()

    def nudge(self,d):
        if self.freeze():self.set_offset(self.offset+d)

    def apply(self):
        if self.draft is None or self.future:return
        stream=self.app.stream
        pair=stream.result if stream else None
        if not pair or pair[2] is None or pair[3] or monotonic()-pair[0]>.65:
            self.message.set('游戏画面暂时中断，恢复跟踪后再确认。')
            return
        self.future=stream.adjust(self.draft[2],self.offset)
        self.deadline=monotonic()+3
        self.message.set('正在核对镜头位置…')
        self.controls()

    def tick(self):
        self.timer=self.win.after(130,self.tick)
        a=self.app
        if self.future:
            if monotonic()>self.deadline:self.future.cancel()
            if not self.future.done():return
            job,self.future=self.future,None
            try:
                if job.cancelled():raise ValueError('画面中断，未调整。请恢复游戏后重试。')
                saved=job.result()
            except Exception as exc:self.message.set(str(exc))
            else:
                self.draft=self.start=None
                self.offset[:]=0
                text='已应用并记住此处地标。可以继续移动，到下一处再校准。' if saved else '已对齐。附近特征不足，暂时无法记住此处。'
                self.message.set(text)
                a.status.set(text)
            self.controls()
        if self.draft is not None:return
        pair=a.stream.result if a.stream else None
        if pair and not pair[3] and pair[2] is not None and monotonic()-pair[0]<.65:
            if self.live is None:self.message.set('同步跟随中。位置正确时也可点「拖动校准」再确认，记住此处。')
            self.live=pair
        else:
            self.live=None
            self.message.set('切回游戏，露出海岸或友邻中心，等待定位。' if not a.stream else '等待恢复跟踪，请移回熟悉的地标附近。')
        self.draw()

    def draw(self):
        a=self.app
        pair=self.draft or self.live
        self.mini.delete('view')
        self.photos=[]
        for c in self.panes:c.delete('all')
        if pair is None:
            self.state.set('等待定位')
            self.position.set('')
            self.change.set('')
            for c,text in zip(self.panes,['等待游戏画面与定位','定位后显示对应范围']):
                c.create_text(253,159,text=text,fill=MUTED,font=(FONT,-15))
            return
        _,img,base,_=pair
        M=translate(base,self.offset)
        x,y=project(np.linalg.inv(M),[[img.shape[1]/2,img.shape[0]/2]])[0]
        self.state.set('暂停预览  ·  调整中' if self.draft else ('同步跟随  ·  游戏投影已隐藏' if a.hidden else '同步跟随'))
        self.position.set(f'中心  X{x:.1f}   Y{y:.1f}    /    '+a.caption)
        dx,dy=self.offset
        self.change.set(f'图纸水平 {dx:+d} 格     垂直 {dy:+d} 格' if self.draft else '金框为当前视野    ·    '+bp.ISLANDS[a.island])
        coords=(footprint(M,img.shape)+.5)*[192/bp.W,159/bp.H]
        self.mini.create_polygon(*coords.flatten().tolist(),fill='',outline=GOLD,width=2,tags='view')
        for i,c in enumerate(self.panes):
            frame=render(img,M,a.groups,a.edges if a.coast.get() else None,i or a.grid.get(),
                         1 if i else .55,a.brush_radius,chart=bool(i))
            h,w=frame.shape[:2]
            if h>319:
                w,h=round(w*319/h),319
                frame=cv.resize(frame,(w,h),interpolation=cv.INTER_AREA)
            self.box=((507-w)//2,(319-h)//2,w,h)
            self.photos.append(ImageTk.PhotoImage(Image.fromarray(cv.cvtColor(frame,cv.COLOR_BGR2RGB))))
            c.create_image(*self.box[:2],anchor='nw',image=self.photos[-1])
        self.highlight()
