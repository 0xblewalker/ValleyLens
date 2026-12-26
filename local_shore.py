"""Local Tafa contour edits. Never modify the shipped survey."""
from pathlib import Path
import os
import json
import numpy as np
import blueprint as bp

FILE=Path(os.getenv('LOCALAPPDATA',Path.home()))/'ValleyLens'/'tafa-shore-v1.json'

def validate(edges):
    graph={}
    for x,y,u,v in edges:
        if not (0<=x<=u<=bp.W and 0<=y<=v<=bp.H and u-x+v-y==1):
            raise ValueError('边界超出地图')
        graph.setdefault((x,y),set()).add((u,v))
        graph.setdefault((u,v),set()).add((x,y))
    if not graph or any(len(n)!=2 for n in graph.values()):
        raise ValueError('不能让黄线交叉或断开')
    todo=[next(iter(graph))]
    while todo:
        todo.extend(graph.pop(todo.pop(),()))
    if graph:raise ValueError('不能切断岛屿或形成内洞')
    return np.array(sorted(edges),dtype=int)

def toggle(edges,x,y):
    sides={(x,y,x+1,y),(x,y,x,y+1),(x+1,y,x+1,y+1),(x,y+1,x+1,y+1)}
    old=set(map(tuple,edges))
    if not old & sides:raise ValueError('请点击紧贴青线的格子')
    return validate(old ^ sides)

def load(default):
    if not FILE.exists():return default
    try:
        rows=json.loads(FILE.read_text('utf8'))
        if not isinstance(rows,list) or any(not isinstance(r,list) or len(r)!=4 or
                any(type(i)!=int for i in r) for r in rows):return default
        return validate(set(map(tuple,rows)))
    except (OSError,ValueError,TypeError,RecursionError):
        return default

def save(edges):
    FILE.parent.mkdir(parents=True,exist_ok=True)
    temp=FILE.with_suffix('.tmp')
    temp.write_text(json.dumps(edges.tolist()),'utf8')
    temp.replace(FILE)

def editor(link,pair):
    import tkinter as tk
    from tkinter import messagebox
    from PIL import Image,ImageTk
    from studio import BG,MINT,INK,PANEL,FONT
    from lattice import project
    from coast import visible_edges
    app=link.app
    win=tk.Toplevel(link.win)
    win.title('塔法黄线修订  /  冻结画面')
    win.configure(bg=BG)
    win.transient(link.win)
    win.attributes('-topmost',app.pin_preview.get())
    win.grab_set()
    history=[app.edges]
    msg=tk.StringVar(value='先核准图纸位置。点击青线旁的一格，向内收或向外扩，让青线贴合游戏黄虚线。')
    tk.Label(win,textvariable=msg,bg=BG,fg=MINT,font=(FONT,-14)).pack(pady=9)
    w=min(960,win.winfo_screenwidth()-80)
    h=min(540,win.winfo_screenheight()-190)
    c=tk.Canvas(win,width=w,height=h,bg=PANEL,highlightthickness=0)
    c.pack()
    if pair:
        _,img,M,_=pair
        H,W=img.shape[:2]
        scale=min(w/W,h/H)
        offset=np.array([(w-W*scale)/2,(h-H*scale)/2])
        c.photo=ImageTk.PhotoImage(Image.fromarray(img[:,:,2::-1]).resize((round(W*scale),round(H*scale))))
        c.create_image(*offset,image=c.photo,anchor='nw')
    else:
        c.create_text(w/2,h/2,fill=INK,text='等待定位时只能恢复默认黄线。请定位后再打开修订窗口。')
    def draw():
        c.delete('line')
        if pair:
            for segment in visible_edges(history[-1],M,W,H):
                c.create_line(*(segment*scale+offset).flatten(),fill='#21ffe5',width=2,tags='line')
        msg.set(f'当前 {len(history[-1])} 段  ·  已调整 {len(history)-1} 次  ·  保存后停止投影，请重新对齐。')
    def click(e):
        if not pair:return
        uv=(np.array([e.x,e.y])-offset)/scale
        if not (0<=uv[0]<W and 0<=uv[1]<H):return
        x,y=np.floor(project(np.linalg.inv(M),[uv])[0]+.5).astype(int)
        try:history.append(toggle(history[-1],x,y))
        except ValueError as err:msg.set(str(err));return
        draw()
    def undo():
        if len(history)>1:history.pop()
        draw()
    def reset():
        history.append(bp.boundary('tafa'))
        draw()
    def commit():
        if not messagebox.askokcancel('保存塔法黄线','仅保存到本机，停止当前投影并关闭联动预览。继续吗？',parent=win):return
        try:
            if np.array_equal(history[-1],bp.boundary('tafa')):FILE.unlink(missing_ok=True)
            else:save(history[-1])
        except OSError as err:msg.set('保存失败 '+str(err));return
        win.destroy()
        app.stop()
        app.edges=history[-1]
        if app.plan:app.select(app.mode)
        app.status.set('塔法黄线已更新，请重新对齐。')
    c.bind('<Button-1>',click)
    win.bind('<Escape>',lambda e:win.destroy())
    for name,fn in [('撤销',undo),('恢复默认',reset),('取消',win.destroy),('保存并停止投影',commit)]:
        tk.Button(win,text=name,command=fn,bg=PANEL,fg=INK,relief='flat',font=(FONT,-14)).pack(side='left',padx=12,pady=10)
    draw()
    msg.set('先核准图纸位置。点击青线旁的一格，向内收或向外扩，让青线贴合游戏黄虚线。')
