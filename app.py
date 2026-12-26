"""ValleyLens · Windows flat blueprint projector."""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic
from pathlib import Path
import tkinter as tk
import sys
import re
from tkinter import filedialog
import cv2 as cv
import numpy as np

import blueprint as bp
import coordinates as coord
import plaza
from coast import visible_edges
from screen import Feed,Glass,MotionStream
from vision import Follow,validate
from hotkeys import Hotkeys

from studio import mount,paint,BG,INK,PANEL,MINT

VERSION='0.7.3'

def report(stage,detail):
    win=sys.getwindowsversion()
    text=re.sub(r'(?i)[a-z]:[\\/][^\r\n]*','[本地路径已隐藏]',str(detail))
    text=re.sub(r'(?i)\buid\s*[:=_-]?\s*\d+','UID [隐藏]',text)
    return f'ValleyLens {VERSION}  |  Windows build {win.build}\n{stage}\n{text}'

class App:
    def __init__(self,root):
        self.root=root
        root.title('谷地投影  /  ValleyLens '+VERSION)
        self.diagnostic=report('尚未连接','请先点击对齐按钮。')
        root.configure(bg=BG,padx=18,pady=14)
        root.resizable(False,False)
        root.option_add('*Font','{Microsoft YaHei UI} 10')
        self.glass=Glass(root)
        self.pool=ThreadPoolExecutor(1)
        self.feed=self.job=self.stream=self.plan=None
        self.previous=self.frame=None
        self.hotkeys=None
        self.hidden=False
        self.shortcuts=tk.StringVar(value='对齐后按 Ctrl + Alt + PgUp 升层  /  PgDn 降层  /  H 隐藏或显示  /  B 笔刷校准')
        self.mode=bp.MODES[0]
        self.level=1
        self.linked=None
        self.pin_preview=tk.BooleanVar(master=root,value=True)
        self.saved={}
        self.planets={}
        self.grid=tk.BooleanVar(value=False)
        self.coast=tk.BooleanVar(value=True)
        self.status=tk.StringVar(value='导入谷地工坊 JSON 存档或 Excel 地形图。')
        self.name=tk.StringVar(value='尚未导入图纸')
        self.count=tk.StringVar()
        mount(self,root)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.after(60,self.tick)

    def transparency(self,value):
        percent=max(0,min(85,int(float(value))))
        self.alpha_label.configure(text=f'透明度 {percent}%')
        self.glass.win.attributes('-alpha',1-percent/100)

    def toggle_overlay(self):
        if not self.feed:return
        self.hidden=not self.hidden
        self.toggle.configure(text='显示投影' if self.hidden else '隐藏投影')
        if self.hidden:self.glass.hide()
        self.status.set('投影已隐藏，仍在跟踪。再按 Ctrl + Alt + H 恢复。' if self.hidden
                        else '投影已显示，切回游戏继续。')

    @property
    def brush_radius(self):
        radius=getattr(getattr(self.stream,'brush',None),'radius',None)
        return radius if isinstance(radius,tuple) else None

    def shortcut(self,key):
        if not self.feed:return
        if key==3:return self.toggle_overlay()
        if key==4:
            item=self.feed.latest
            if self.stream and not self.hidden and item and self.feed.bounds(item[1]):
                self.stream.brush_event.set()
            else:self.status.set('请先对齐并切回游戏，显示投影后再按 Ctrl + Alt + B')
            return
        if key not in (1,2):return
        floor=1 if self.mode=='逐层堆山' else 0
        n=self.level+(1 if key==1 else -1)
        self.select_level(max(floor,min(len(bp.COLORS)-1,n)))

    def choose(self):
        path=filedialog.askopenfilename(filetypes=[('谷地工坊图纸','*.json *.xlsx'),('JSON 存档','*.json'),('Excel 地形图','*.xlsx')])
        if not path:return
        self.try_open(path)

    def try_open(self,path):
        try:self.open(path)
        except (OSError,ValueError) as exc:self.status.set('导入失败，保留原图纸。'+str(exc)[:48])

    def open(self,path):
        plan=bp.load(path)
        self.saved[plan[0]]=(plan,Path(path).stem[:14]+' · '+Path(path).suffix[1:].upper())
        self.switch(plan[0],reset=True)

    def switch(self,island,reset=False):
        if not reset and self.plan and self.island==island:return
        edges=bp.boundary(island)
        if island=='tafa' and not getattr(self,'testing',False):
            import local_shore
            edges=local_shore.load(edges)
        self.stop()
        self.island,self.edges=island,edges
        for key,b in self.planets.items():
            b.configure(bg=MINT if key==island else PANEL,fg=BG if key==island else INK)
        note='塔法黄线为推算值，建议用友邻中心复核。' if island=='tafa' else ''
        if island in self.saved:
            self.plan,self.filename=self.saved[island]
        if not self.plan:
            paint(self,empty=True)
            self.count.set(bp.ISLANDS[island]+'   /   等待图纸')
            self.status.set(note+'导入时会自动选择图纸对应的星球。')
            return
        self.name.set(('跨星球 · ' if self.plan[0]!=island else '')+bp.ISLANDS[self.plan[0]]+'图纸  /  '+self.filename)
        self.select(bp.MODES[0] if reset else self.mode)
        if self.preview.active:self.preview.update()
        if self.plan[0]!=island:note='沿用另一星球的图纸坐标，边界可能不符。'+note
        self.status.set(note+('图纸已载入，选择海岸或友邻中心对齐。' if reset else '已切换星球，请重新对齐。'))

    def select_level(self,n):
        self.level=n
        self.select('逐层堆山' if self.mode=='逐层堆山' and n else '本层顶面')

    def select(self,mode):
        self.mode=mode
        if mode=='逐层堆山':self.level=max(1,self.level)
        for m,b in zip(bp.MODES,self.options):
            b.configure(bg=MINT if m==mode else PANEL,fg=BG if m==mode else INK)
        single=mode in bp.MODES[3:]
        for n,b in enumerate(self.keys):
            b.configure(text=('✓' if single and n==self.level else '')+str(n+1)+' 层')
        self.caption=mode+(f'  ·  第 {self.level+1} 层' if single else '')
        if not self.plan:return
        self.groups=bp.layers(self.plan,mode,self.level)
        selected=np.logical_or.reduce([mask for mask,_,_ in self.groups])
        if not selected.any():self.caption+='  ·  本层无目标'
        if self.plan[0]!=self.island:self.caption+='  ·  沿用'+bp.ISLANDS[self.plan[0]]+'图纸'
        paint(self)
        self.count.set(f'{self.caption}   ·   {selected.sum()} 格   /   水体 {(selected & self.plan[2]).sum()} 格')
        if single and not selected.any():self.status.set('这一层没有目标格。第 1 层只显示平地水体。')
        elif self.feed:self.status.set('已切换到'+self.caption+'，切回游戏继续。')
        else:self.status.set('逐层堆山包含更高层的地基。顶面模式只显示目标高度等于所选层的格子。')

    def link_views(self):
        if not self.plan:
            self.status.set('请先导入图纸，再打开联动预览。')
            return
        if self.linked:
            self.linked.win.deiconify()
            self.linked.win.lift()
            return
        if not self.feed:self.start(plaza.AUTO)
        if not self.feed:return
        from linked import Linked
        self.linked=Linked(self)

    def start(self,region):
        if not self.plan:
            self.status.set('请先导入 JSON 或 XLSX 图纸。')
            return
        self.stop()
        try:self.feed=Feed()
        except Exception as exc:
            self.diagnostic=report('连接游戏失败',exc)
            self.status.set((str(exc) if isinstance(exc,ValueError) else '游戏窗口捕获启动失败。')+'  点右下角「诊断信息」查看详情。')
            return
        self.diagnostic=report('窗口捕获已启动 · '+self.feed.mode,'\n'.join(self.feed.attempts) or '首次启动成功')
        self.region=region
        self.hotkeys=Hotkeys()
        if self.hotkeys.missing:
            self.shortcuts.set('快捷键被占用  ·  Ctrl + Alt + '+' / '.join(self.hotkeys.missing)+'，请关闭冲突程序后重新对齐')
        self.toggle.configure(state='normal')
        self.started=monotonic()
        self.size=None
        self.last=0
        hint='请露出岛角两侧黄线、沿岸台阶或友邻中心橙框'
        if region==plaza.CENTER:hint='鼠标停在花心旁露出白格，或选移动物品露出橙框'
        elif region.endswith('角'):hint='露出横竖黄线和连接台阶'
        elif region.endswith('岸'):hint='露出不同宽度的台阶，鼠标停在平地显示白格'
        self.hint=region+' · 朝北拉远停稳，'+hint
        self.status.set('切回游戏。'+self.hint)

    def show_report(self):
        win=tk.Toplevel(self.root)
        win.title('谷地投影 · 诊断信息')
        win.transient(self.root)
        win.configure(bg=BG,padx=16,pady=15)
        tk.Label(win,text='请先检查内容，确认后再复制分享。不会自动上传。',bg=BG,fg=MINT).pack(anchor='w')
        box=tk.Text(win,width=68,height=12,wrap='word',bg=PANEL,fg=INK,relief='flat',padx=10,pady=10)
        box.pack(pady=12)
        box.insert('1.0',self.diagnostic)
        box.configure(state='disabled')
        def copy():
            self.root.clipboard_clear()
            self.root.clipboard_append(box.get('1.0','end-1c'))
            btn.configure(text='已复制')
        btn=tk.Button(win,text='复制诊断信息',command=copy,bg=MINT,fg=BG,relief='flat')
        btn.pack(side='right')

    def stop(self):
        if self.linked:self.linked.close()
        self.glass.hide()
        if self.hotkeys:
            self.hotkeys.stop()
            self.hotkeys=None
        self.hidden=False
        self.toggle.configure(text='隐藏投影',state='disabled')
        self.shortcuts.set('对齐后按 Ctrl + Alt + PgUp 升层  /  PgDn 降层  /  H 隐藏或显示  /  B 笔刷校准')
        job,stream,feed=self.job,self.stream,self.feed
        self.job=self.stream=self.feed=self.previous=self.frame=None
        self.preview.clear()
        if self.preview.active:self.preview.update()
        if job:job.cancel()
        try:
            if stream:stream.stop()
        finally:
            if feed:feed.stop()
        self.status.set('投影已停止，图纸仍保留。')

    def close(self):
        try:self.stop()
        finally:
            self.pool.shutdown(wait=False,cancel_futures=True)
            self.root.destroy()

    def tick(self):
        try:
            self.update()
            if self.linked:self.linked.keep_above_game()
        except Exception as exc:
            self.diagnostic+='\n运行中断\n'+report('捕获或跟踪',exc)
            self.stop()
            self.status.set('已暂停。'+str(exc)[:64])
        self.root.after(45,self.tick)

    def update(self):
        if not self.feed:return
        if self.hotkeys:
            for key in self.hotkeys.poll():self.shortcut(key)
        if self.feed.closed:raise ValueError('捕获会话已结束，请确认游戏窗口仍可见。')
        item=self.feed.latest
        if not item:
            if monotonic()-self.started>8:raise ValueError('没有收到游戏画面，请用无边框窗口重新对齐。')
            return
        t,img=item
        if self.size is None:
            self.size=img.shape
            self.diagnostic+=f'\n首帧 {img.shape[1]} × {img.shape[0]}'
        if self.size!=img.shape:raise ValueError('游戏窗口尺寸已变，请重新对齐。')
        self.preview.update()
        pos=self.feed.bounds(img)
        if not pos or monotonic()-t>.65:
            self.glass.hide()
            if monotonic()-t>8:self.status.set('画面中断，恢复游戏窗口后请核对位置。')
            elif self.feed.mismatch:self.status.set('捕获尺寸与窗口不一致，请改用无边框窗口。')
            return
        if self.stream:
            if self.hidden:return
            item=self.stream.result
            if not item or (not item[3] and monotonic()-item[0]>.65):
                self.glass.hide()
                return
            _,img,M,error=item
            if error or M is None:
                self.glass.caption='跟踪中断，返回上一个地标或重新对齐'
                self.status.set(self.glass.caption)
                self.glass.show(pos,img,[])
                return
            if self.status.get().startswith(('跟踪中断','画面中断','捕获尺寸')):
                self.status.set('跟踪已恢复，请核对白格后继续。')
            h,w=img.shape[:2]
            shore=visible_edges(self.edges,M,w,h) if self.coast.get() else None
            self.glass.caption=self.caption+'  ·  '+self.quality+'  /  '+bp.ISLANDS[self.island]
            self.glass.caption+='  ·  v'+VERSION
            if monotonic()<self.stream.return_notice:self.glass.caption+='  ·  已按地标复位'
            elif monotonic()<self.stream.white_notice:self.glass.caption+='  ·  白格已校准'
            until,msg=self.stream.brush.notice
            if monotonic()<until:self.glass.caption=msg
            radius=self.brush_radius
            self.glass.show(pos,img,bp.polygons(self.groups,M,img.shape,radius),
                            grid=M if self.grid.get() else None,shore=shore,
                            revision=(M.tobytes(),radius,self.glass.caption,self.grid.get(),self.coast.get()))
            return
        if self.job and self.job.done():
            job,self.job=self.job,None
            try:
                M,n,k=job.result()
                center=validate(M,self.frame.shape)
                # A zoom around the centre can leave its coordinates unchanged.
                if self.previous is not None and self.agrees(self.previous,M,self.frame.shape):
                    tracker=Follow(self.frame,M)
                    tracker.locked=True
                    tracker.shore_edges=self.edges
                    tracker.plaza_pool=self.pool
                    if n==0:tracker.shore_status='友邻中心已锁定'
                    self.stream=MotionStream(self.feed,tracker)
                    self.quality=k if isinstance(k,str) else (('花心白格' if k==81 else '中心橙框') if not n else ('平面投影' if k else '黄线粗定位，请核对白格'))
                    self.status.set(('已对齐。' if k else '黄线粗定位，请先核对白格。')+'切换图层后返回游戏即可。')
                    return
                self.previous=M.copy()
                self.hint='已找到位置，保持镜头不动，正在复核'
            except ValueError as exc:
                self.previous=None
                self.hint=self.region+' · '+str(exc)
        if not self.job and t>self.last+.35:
            self.frame,self.last=img,t
            self.job=self.pool.submit(plaza.start_match,img,self.edges,self.region)
        self.glass.caption=self.hint
        if not self.hidden:self.glass.show(pos,img,[])

    @staticmethod
    def agrees(previous,current,shape):
        h,w=shape[:2]
        center=validate(current,shape)
        if np.linalg.norm(center-validate(previous,shape))>=.15:return False
        points=coord.project(np.linalg.inv(previous),[[.2*w,.2*h],[.8*w,.2*h],[.5*w,.8*h]])
        drift=np.linalg.norm(coord.project(previous,points)-coord.project(current,points),axis=1)
        pitch=np.linalg.norm(coord.project(current,[center+[1,0]])[0]-[w/2,h/2])
        return drift.max()<.18*pitch

if __name__=='__main__':
    import sys
    root=tk.Tk()
    if sys.argv[1:]==['--self-test']:root.withdraw()
    app=App(root)
    if sys.argv[1:]==['--self-test']:
        app.testing=True
        from tempfile import TemporaryDirectory
        import json
        with TemporaryDirectory() as tmp:
            for island in bp.ISLANDS:
                p=Path(tmp)/'test.json'
                p.write_text(json.dumps(dict(format='petitmaker.map',version=3,templateId=island,
                                            cells='3400*_,t2:9,20259*_')),encoding='utf8')
                app.open(p)
                assert len(app.regions)==10
                app.views[True].invoke()
                assert app.preview.active
                app.views[False].invoke()
                app.select_level(9)
                assert app.groups[0][0].sum()==1 and len(app.edges)>500
                turn=(153,11,154,11) if island=='tafa' else (153,9,154,9)
                assert turn in set(map(tuple,app.edges))
        from linked import Linked
        app.linked=Linked(app)
        app.linked.win.withdraw()
        app.linked.draw()
        app.linked.close()
        app.transparency(65)
        assert abs(app.glass.win.attributes('-alpha')-.35)<.01
        root.update_idletasks()
        app.close()
        sys.exit(0)
    if len(sys.argv)==2 and sys.argv[1]:app.try_open(sys.argv[1])
    root.mainloop()

