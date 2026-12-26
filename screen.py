import ctypes as C
import sys
from ctypes import wintypes as W
from time import monotonic
from threading import Event,Thread
from queue import SimpleQueue,Empty
from concurrent.futures import Future
import tkinter as tk
from windows_capture import WindowsCapture
import cv2 as cv

u=C.windll.user32
u.SetProcessDPIAware()
u.GetForegroundWindow.restype=W.HWND
u.GetParent.restype=W.HWND
u.GetParent.argtypes=[W.HWND]
u.GetWindowRect.argtypes=[W.HWND,C.POINTER(W.RECT)]
u.IsWindowVisible.argtypes=[W.HWND]
u.IsIconic.argtypes=[W.HWND]
u.GetWindowTextW.argtypes=[W.HWND,W.LPWSTR,C.c_int]
u.GetClassNameW.argtypes=[W.HWND,W.LPWSTR,C.c_int]

def raise_preview(win,game_hwnd):
    """Raise only a mapped preview over the foreground game without activation."""
    if u.GetForegroundWindow()!=game_hwnd or not win.winfo_viewable():return False
    hwnd=W.HWND(u.GetParent(win.winfo_id()))
    if not hwnd or u.IsIconic(hwnd):return False
    # NOMOVE | NOSIZE | NOACTIVATE | NOOWNERZORDER
    return bool(u.SetWindowPos(hwnd,W.HWND(-1),0,0,0,0,0x0053))

def pointer(pos):
    p=W.POINT()
    if u.GetCursorPos(C.byref(p)):return p.x-pos[0],p.y-pos[1]

def game():
    wins=[]
    @C.WINFUNCTYPE(W.BOOL,W.HWND,W.LPARAM)
    def visit(hwnd,_):
        title=C.create_unicode_buffer(300)
        kind=C.create_unicode_buffer(128)
        u.GetWindowTextW(hwnd,title,300)
        u.GetClassNameW(hwnd,kind,128)
        if u.IsWindowVisible(hwnd) and kind.value=='UnityWndClass' and title.value.strip().lower().replace(' ','') in ('petitplanet','星布谷地'):
            wins.append(hwnd)
        return True
    u.EnumWindows(visit,0)
    if len(wins)!=1 or u.IsIconic(wins[0]):raise ValueError('请打开星布谷地，保持窗口可见，再点连接')
    return wins[0]

class Feed:
    def __init__(self):
        self.hwnd=game()
        self.latest=None
        self.closed=False
        self.mismatch=False
        self.attempts=[]
        build=sys.getwindowsversion().build
        # Optional WGC properties can fail at session startup. Never change
        # the source window or fall back to capturing the entire desktop.
        native=build>=26100
        cursor=False if build>=19041 else None
        modes=[('系统限帧',False,50)] if native else []
        if cursor is False:modes.append(('软件限帧',False,None))
        modes.append(('系统默认',None,None))
        for mode,cursor,interval in modes:
            self.mode=mode
            try:
                self._start(cursor,interval)
                return
            except Exception as exc:
                self.attempts.append(f'{mode} · {type(exc).__name__} · {exc}')
                msg=str(exc).lower()
                if not any(word in msg for word in ('not supported','unsupported','minimum update interval',
                                                     'cursor capture','不支持','0x80004002','0x80004001')):
                    break
        self.capture=None
        raise RuntimeError('\n'.join(self.attempts))

    def _start(self,cursor,interval):
        capture=WindowsCapture(window_hwnd=self.hwnd,cursor_capture=cursor,minimum_update_interval=interval)
        self.capture=capture
        self.closed=False
        self.latest=None
        @capture.event
        def on_frame_arrived(frame,control):
            if self.capture is not capture or self.closed:return
            now=monotonic()
            if interval is None and self.latest and now-self.latest[0]<.049:return
            self.latest=(now,cv.cvtColor(frame.frame_buffer,cv.COLOR_BGRA2BGR))
        @capture.event
        def on_closed():
            if self.capture is capture:self.closed=True
        self.control=capture.start_free_threaded()

    def bounds(self,img):
        self.mismatch=False
        if self.closed or u.IsIconic(self.hwnd) or u.GetForegroundWindow()!=self.hwnd:return
        r=W.RECT()
        if C.windll.dwmapi.DwmGetWindowAttribute(W.HWND(self.hwnd),9,C.byref(r),C.sizeof(r))!=0:return
        if abs(r.right-r.left-img.shape[1])>2 or abs(r.bottom-r.top-img.shape[0])>2:
            self.mismatch=True
            return
        return r.left,r.top

    def stop(self):
        was_closed=self.closed
        self.closed=True
        self.capture=None
        if not was_closed:self.control.stop()

from brush import Brush

class MotionStream:
    """Track the freshest available frame independently of Tk drawing."""
    def __init__(self,feed,tracker):
        self.done=Event()
        self.result=None
        self.edits=SimpleQueue()
        self.brush_event=Event()
        self.brush=Brush()
        self.white_notice=self.return_notice=0
        def run():
            prev=0
            lost=None
            while not self.done.is_set():
                item=feed.latest
                if not item or item[0]==prev:
                    self.done.wait(.005)
                    continue
                prev,img=item
                try:
                    delayed=lost is not None and monotonic()-lost>=4
                    pose=tracker.relock(img) if delayed else tracker.step(img)
                    self.white_notice=tracker.white_notice
                    self.return_notice=tracker.return_notice
                    if self.brush_event.is_set():
                        self.brush_event.clear()
                        self.brush.request()
                    if self.brush.pending is not None:
                        old=self.brush.radius
                        try:
                            corrected=self.brush.check(img,pose)
                            if corrected is not None:
                                pose=tracker.commit_brush(img,corrected)
                                if pose is not corrected:
                                    self.brush.cycle=None
                                    self.brush.notice=(monotonic()+5,'海岸优先 · 仅调整水格大小')
                        except (ValueError,cv.error,np.linalg.LinAlgError):
                            self.brush.radius=old
                            self.brush.pending=self.brush.cycle=None
                            self.brush.notice=(monotonic()+4,'笔刷校准失败，保留原定位')
                    try:edit=self.edits.get_nowait()
                    except Empty:edit=None
                    if edit is not None:
                        future,frozen,offset=edit
                        if future.set_running_or_notify_cancel():
                            try:
                                pose,saved=tracker.commit_drag(img,frozen,offset)
                                self.brush.pending=self.brush.cycle=None
                                self.brush.notice=(monotonic()+3,'手动对齐 · 已记住地标' if saved else '手动对齐 · 地标特征不足')
                                future.set_result(saved)
                            except Exception as exc:future.set_exception(exc)
                    lost=None
                    self.result=(prev,img,pose,None)
                except Exception as exc:
                    self.brush_event.clear()
                    self.brush.pending=None
                    if lost is None:lost=monotonic()
                    message=('OpenCV '+str(exc.func)) if isinstance(exc,cv.error) else str(exc)
                    self.result=(prev,img,None,message[:70])
                    self.done.wait(.25 if monotonic()-lost>=4 else .035)
        self.thread=Thread(target=run,daemon=True)
        self.thread.start()
    def adjust(self,frozen,offset):
        future=Future()
        self.edits.put((future,frozen.copy(),tuple(offset)))
        return future

    def stop(self):
        self.done.set()
        self.thread.join(timeout=1)

class Glass:
    def __init__(self,root):
        self.win=tk.Toplevel(root)
        self.win.withdraw()
        self.win.overrideredirect(True)
        self.win.attributes('-topmost',True,'-transparentcolor','#010101','-alpha',.76)
        self.pad=tk.Canvas(self.win,bg='#010101',highlightthickness=0)
        self.pad.pack(fill='both',expand=True)
        self.last=None
        self.raised_at=0
        self.drawn=None
    def hide(self):
        if self.last is not None:self.win.withdraw()
        self.last=None
        self.drawn=None
    def show(self,pos,img,shapes,readout='',grid=None,*,shore=None,revision=None):
        if not pos:return self.hide()
        x,y=pos
        h,w=img.shape[:2]
        if self.last!=(x,y,w,h):
            self.win.geometry(f'{w}x{h}+{x}+{y}')
            self.win.update_idletasks()
            hwnd=W.HWND(u.GetParent(self.win.winfo_id()))
            style=u.GetWindowLongW(hwnd,-20)
            # Only the guide window is layered, non-activating and mouse-transparent.
            u.SetWindowLongW(hwnd,-20,style|0x080800a0)
            if u.GetWindowLongW(hwnd,-20)&0x08080020!=0x08080020:
                raise ValueError('无法设置鼠标穿透，已停用投影')
            u.ShowWindow(hwnd,4)
            self.win.deiconify()
            self.last=(x,y,w,h)
        if monotonic()-self.raised_at>.4:
            # Reassert only our passive window, preserving keyboard focus.
            hwnd=W.HWND(u.GetParent(self.win.winfo_id()))
            u.SetWindowPos(hwnd,W.HWND(-1),0,0,0,0,0x0013)
            self.raised_at=monotonic()
        # Keep the canvas intact between identical poses. Still reassert
        # window order and check focus above on every update.
        if revision is not None and revision==self.drawn:return
        self.drawn=None
        self.pad.delete('all')
        for color,pts,fill in shapes:
            self.pad.create_polygon(*pts.flatten().tolist(),outline=color,width=2,fill=color if fill else '',stipple='gray50' if fill else '')
        if grid is not None:
            from coordinates import paint_grid
            paint_grid(self.pad,grid,w,h,labels=True)
        if shore is not None:
            from coast import paint_outline
            paint_outline(self.pad,shore)
        self.pad.create_text(w//2,36,text=self.caption+'    ·    Alt+Tab 隐藏',fill='white',font=('Microsoft YaHei UI',12,'bold'))
        if readout:
            self.pad.create_rectangle(w//2-335,54,w//2+335,87,fill='#10222b',outline='#7ce3c0')
            self.pad.create_text(w//2,70,text=readout,fill='white',font=('Microsoft YaHei UI',11,'bold'))
        self.drawn=revision

