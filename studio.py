"""Chart and controls for the flat projector. Dimensions are physical pixels."""
import tkinter as tk
import cv2 as cv
import numpy as np
from PIL import Image,ImageTk,ImageDraw,ImageColor
import blueprint as bp
import plaza

BG='#0c1c27'
PANEL='#203b4a'
INK='#f1f6f2'
MINT='#79e6c2'
CARD='#132b39'
MUTED='#a3bdc8'
GOLD='#ffcf80'
FONT='Microsoft YaHei UI'

def mark():
    art=Image.new('RGBA',(256,256))
    d=ImageDraw.Draw(art)
    d.rounded_rectangle((0,0,255,255),radius=67,fill='#173c4b')
    d.ellipse((145,39,199,93),fill=GOLD)
    d.polygon([(26,150),(101,52),(146,118),(166,98),(229,150)],fill=MINT)
    d.polygon([(69,114),(101,72),(127,110),(98,97)],fill='#efffea')
    for y,col in [(176,MINT),(206,'#63aec7')]:
        d.line([(x,y+8*np.sin((x-29)*np.pi/80)) for x in range(34,224)],fill=col,width=11)
    return art

def chart(edges,groups,*,raw=False):
    # Scanline parity gives the fill inside the measured construction rim.
    rim=np.zeros((bp.H,bp.W+1),np.uint8)
    for x,y,u,v in edges:
        if x==u:rim[y,x]^=1
    land=np.repeat(np.repeat(np.bitwise_xor.accumulate(rim,axis=1)[:,:-1],3,0),3,1)
    img=np.full((420,507,3),(12,33,48),np.uint8)
    distance=cv.distanceTransform(1-land,cv.DIST_L2,3)
    for limit,color in [(22,(15,43,58)),(12,(19,57,70)),(5,(24,72,81))]:
        img[distance<limit]=color
    img[land>0]=(32,67,75)
    for x in range(0,507,24):img[:,x]+=6
    for y in range(0,420,24):img[y]+=6
    for mask,color,_ in groups:
        img[np.repeat(np.repeat(mask,3,0),3,1)]=ImageColor.getrgb(color)
    for x,y,u,v in edges:cv.line(img,(3*x,3*y),(3*u,3*v),(121,230,194))
    return img if raw else ImageTk.PhotoImage(Image.fromarray(img))

def paint(app,empty=False):
    c=app.map
    c.delete('all')
    app.photo=chart(app.edges,[] if empty else app.groups)
    c.create_image(0,0,anchor='nw',image=app.photo)
    for x in range(12,500,12):
        k=6 if x%48==0 else 2
        c.create_line(x,0,x,k,fill='#63889a')
        c.create_line(x,420,x,420-k,fill='#63889a')
    for y in range(12,420,12):
        k=6 if y%48==0 else 2
        c.create_line(0,y,k,y,fill='#63889a')
        c.create_line(507,y,507-k,y,fill='#63889a')
    c.create_text(21,21,text='N',font=('Consolas',-13,'bold'),fill=INK)
    c.create_polygon(21,32,14,53,21,48,28,53,fill=GOLD)
    if empty:
        c.create_text(253,179,text='导入谷地工坊图纸',fill=INK,font=(FONT,-20,'bold'))
        c.create_text(253,211,text='JSON 存档    /    Excel 地形图',fill=MINT,font=(FONT,-14))
        c.create_text(253,243,text='点击地图选择文件',fill=MUTED,font=(FONT,-13))
        c.configure(cursor='hand2')
    else:
        c.configure(cursor='crosshair')
        x,y=89*3+1,81*3+1
        c.create_oval(x-6,y-6,x+6,y+6,outline=GOLD,width=1)
        c.create_oval(x-2,y-2,x+2,y+2,fill=GOLD,outline='')

from seascape import Pen,panorama,S,tint
from math import sin
from functools import lru_cache

@lru_cache(maxsize=120)
def surface(w,h,bg,fg,icon,hover,active,number):
    im=Image.new('RGBA',(w*S,h*S))
    p=Pen(im)
    if hover:bg='#2e5061' if bg==PANEL else '#98f5d8' if bg==MINT else bg
    p.box(0,0,w-1,h-1,9,bg)
    if icon=='level':
        shadow=tint(bg,'#13304d',.26)
        for i in range(3):
            p.line([(x,h-5-i*3+2.1*sin(x*.18+number*.86)) for x in range(4,w-4)],shadow,.85)
        if active or hover:
            p.box(0,0,w-1,h-1,9,'#ffedbe' if active else '#ffffff')
            p.box(2,2,w-5,h-5,7,'#142e3a')
            p.box(3.5,3.5,w-8,h-8,6,bg)
    if icon and icon!='level':
        x,y=(20,h/2-1)
        if icon in ('shore','center'):x=w/2-69
        if icon=='file':x=24
        def l(pts,width=1.6):p.line([(x+u,y+v) for u,v in pts],fg,width)
        def circle(r):
            p.dot(x,y,r,fg);p.dot(x,y,r-1.5,bg)
        if icon in ('water','shore'):
            for off in (0,5):l([(u,off+1.35*sin(u*.56)) for u in range(-9,10)])
            if icon=='shore':l([(-6,-4),(-2,-9),(3,-4)])
        if icon=='hill':l([(-10,6),(-2,-7),(6,6),(-10,6)]);l([(1,-2),(5,-6),(11,6),(5,6)])
        if icon=='all':
            for u in (-8,1):
                for v in (-8,1):p.box(x+u,y+v,7,7,1.6,fg)
        if icon in ('stack','top'):
            l([(-9,-3),(0,-8),(9,-3),(0,1),(-9,-3)])
            if icon!='top':l([(-9,1),(0,5),(9,1)])
            if icon=='stack':l([(-9,5),(0,9),(9,5)])
        if icon=='eye':
            l([(-9,0),(-5,-4),(0,-6),(5,-4),(9,0),(5,4),(0,6),(-5,4),(-9,0)])
            p.dot(x,y,2.6,fg)
        if icon=='center':
            circle(7)
            l([(0,-10),(0,-4)]);l([(0,4),(0,10)]);l([(-10,0),(-4,0)]);l([(4,0),(10,0)])
            p.dot(x,y,1.6,fg)
        if icon=='file':
            l([(-8,0),(-8,7),(8,7),(8,0)])
            l([(0,-9),(0,3)]);l([(-5,-2),(0,3),(5,-2)])
    return im.resize((w,h),Image.Resampling.LANCZOS)

class Key(tk.Canvas):
    def __init__(self,p,x,y,w,h,title,fn,accent=False,icon='',back=None):
        super().__init__(p,width=w,height=h,highlightthickness=0,bd=0,takefocus=True,bg=p['bg'],cursor='hand2')
        self.place(x=x,y=y,width=w,height=h)
        self.w,self.h,self.icon,self.fn=w,h,icon,fn
        self.bg,self.fg=(MINT,BG) if accent else (PANEL,INK)
        self.text=title
        self.state='normal'
        self.hover=False
        self.back=back
        self.redraw()
        self.bind('<Enter>',lambda e:self.focused(True))
        self.bind('<Leave>',lambda e:self.focused(False))
        self.bind('<ButtonRelease-1>',lambda e:self.invoke() if 0<=e.x<w and 0<=e.y<h else None)
        for key in ('<Return>','<space>'):self.bind(key,lambda e:self.invoke())
        self.bind('<FocusIn>',lambda e:self.focused(True))
        self.bind('<FocusOut>',lambda e:self.focused(False))

    def focused(self,state):
        self.hover=state
        self.redraw()

    def invoke(self):
        if self.state=='normal':return self.fn()

    def configure(self,**kw):
        for key in ('bg','fg','text','state'):
            if key in kw:setattr(self,key,kw[key])
        super().configure(cursor='hand2' if self.state=='normal' else 'arrow')
        self.redraw()

    def redraw(self):
        self.delete('all')
        disabled=self.state=='disabled'
        fg='#77919b' if disabled else self.fg
        level=self.icon=='level'
        active=self.text.startswith('✓')
        title=self.text.lstrip('✓')
        tile=surface(self.w,self.h,self.bg,fg,self.icon,self.hover and not disabled,active,
                     int(title.split()[0]) if level else 0)
        if self.back is not None:
            base=self.back.copy()
            base.paste(tile,(0,0),tile);tile=base
        self.art=ImageTk.PhotoImage(tile)
        self.create_image(0,0,anchor='nw',image=self.art)
        self.create_text(self.w/2+(9 if self.icon and not level else 0),self.h/2-(3 if level else 1),
                         text=title,fill=fg,font=(FONT,-13 if level else -14,
                         'bold' if level or self.bg in (MINT,GOLD) else 'normal'))

def mount(a,root):
    root.configure(bg=BG,padx=0,pady=0)
    root.geometry('944x700')
    root.option_add('*Font','{Microsoft YaHei UI} -14')
    def panel(parent,x,y,w,h,bg=CARD):
        f=tk.Frame(parent,bg=bg)
        f.place(x=x,y=y,width=w,height=h)
        return f
    def text(p,x,y,title,color=INK,size=14,bold=False,var=None,width=None):
        l=tk.Label(p,bg=p['bg'],fg=color,font=(FONT,-size,'bold' if bold else 'normal'),
                   text=title,textvariable=var,anchor='w',padx=0,pady=0)
        l.place(x=x,y=y,width=width)
        return l
    a.icon=ImageTk.PhotoImage(mark().resize((46,46),Image.Resampling.LANCZOS))
    root.iconphoto(True,a.icon)
    scene=panorama()
    hero=tk.Canvas(root,bg=BG,highlightthickness=0)
    hero.place(x=0,y=0,width=944,height=123)
    a.banner=ImageTk.PhotoImage(scene)
    hero.create_image(0,0,anchor='nw',image=a.banner)
    hero.create_text(30,36,text='谷地投影',fill='#fff5d8',font=(FONT,-32,'bold'),anchor='w')
    hero.create_text(32,68,text='V A L L E Y   L E N S    /    0.7',fill=MINT,font=('Segoe UI',-11,'bold'),anchor='w')
    a.name.trace_add('write',lambda *_:hero.itemconfigure('filename',text=a.name.get()))
    hero.create_text(32,97,text=a.name.get(),tags='filename',fill='#c5dfe6',font=(FONT,-13),anchor='w')
    upload=Key(root,784,40,134,42,'导入图纸',a.choose,True,'file',scene.crop((784,40,918,82)))
    upload.configure(bg=GOLD)
    left=panel(root,19,134,539,510)
    from preview import Preview
    def show(active):
        for key,button in a.views.items():
            button.configure(bg=MINT if key==active else PANEL,fg=BG if key==active else INK)
        a.readout.set('青色  水体     /     金点  友邻中心')
        a.preview.switch(active)
    a.views={on:Key(left,16+on*87,7,82,31,title,lambda v=on:show(v),not on)
             for on,title in [(False,'全岛图纸'),(True,'游戏预览')]}
    a.readout=tk.StringVar(value='青色  水体     /     金点  友邻中心')
    text(left,196,14,'',MUTED,12,var=a.readout,width=172)
    for i,(key,title) in enumerate(bp.ISLANDS.items()):
        a.planets[key]=Key(left,371+i*78,7,73,31,title,lambda k=key:a.switch(k))
    a.map=tk.Canvas(left,width=507,height=420,bg=BG,highlightthickness=0)
    a.map.place(x=16,y=45)
    a.preview=Preview(a,tk.Canvas(left,bg=BG,highlightthickness=0))
    a.map.bind('<Button-1>',lambda e:a.choose() if not a.plan else None)
    def hover(e):
        x,y=e.x//3,e.y//3
        if a.plan and 0<=x<bp.W and 0<=y<bp.H:
            _,heights,water=a.plan
            h=int(heights[y,x])
            what='水体' if water[y,x] else '山体' if h else '无施工标记'
            a.readout.set(f'X{x}  Y{y}  /  '+(f'{h+1}层 ' if h or water[y,x] else '')+what)
    a.map.bind('<Motion>',hover)
    a.map.bind('<Leave>',lambda e:a.readout.set('青色  水体     /     金点  友邻中心'))
    text(left,16,477,'',MINT,13,True,var=a.count,width=360)
    Key(left,383,470,140,32,'联动预览与校准',a.link_views,True)
    right=panel(root,571,134,354,510)
    text(right,18,11,'显示内容',INK,15,True)
    text(right,224,12,'✦    ✧    ✦',GOLD,13)
    a.options=[]
    icons=['all','water','hill','top','stack']
    for i,name in enumerate(bp.MODES):
        a.options.append(Key(right,17+163*(i%2),41+39*(i//2),156,34,name,lambda m=name:a.select(m),i==0,icons[i]))
    a.toggle=Key(right,180,119,156,34,'隐藏投影',a.toggle_overlay,icon='eye')
    a.toggle.configure(state='disabled')
    text(right,18,165,'目标层数',INK,15,True)
    text(right,224,166,'第 1 层为平地',MUTED,13)
    a.keys=[]
    for i,color in enumerate(bp.COLORS):
        b=Key(right,17+65*(i%5),194+42*(i//5),59,38,f'{i+1} 层',lambda n=i:a.select_level(n),icon='level')
        b.configure(bg=color,fg=BG)
        a.keys.append(b)
    for i,(title,var) in enumerate([('坐标网格',a.grid),('黄线轮廓',a.coast)]):
        tk.Checkbutton(right,text=title,variable=var,bg=CARD,fg=INK,selectcolor=PANEL,cursor='hand2',
                       activebackground=CARD,activeforeground=MINT).place(x=15+162*i,y=282)
    a.alpha_label=text(right,18,320,'透明度 24%',MUTED,13,width=95)
    a.slider=tk.Scale(right,from_=0,to=85,orient='horizontal',resolution=1,showvalue=False,
                      bg=MINT,fg=INK,troughcolor=PANEL,activebackground='#b1f5df',borderwidth=0,
                      highlightthickness=0,sliderlength=17,relief='flat',command=a.transparency)
    a.slider.set(24)
    a.slider.place(x=116,y=322,width=219,height=16)
    panel(right,18,354,318,1,'#315061')
    a.regions={}
    for i,row in enumerate(plaza.REGIONS):
        for j,name in enumerate(row):
            a.regions[name]=Key(right,17+j*108,361+i*34,103,30,name,
                                lambda region=name:a.start(region))
    a.regions[plaza.AUTO]=Key(right,17,465,210,34,'自动识别并投影',lambda:a.start(plaza.AUTO),True,'shore')
    stop=Key(right,233,465,103,34,'停止投影',a.stop)
    stop.configure(bg=CARD,fg='#ffac9b')
    text(root,22,651,'',INK,14,var=a.status,width=780)
    text(root,22,676,'',MUTED,12,var=a.shortcuts,width=780)
    Key(root,812,655,112,34,'诊断信息',a.show_report)
    a.switch('hexia')
