"""Register only named Windows shortcuts on a dedicated message queue."""
import ctypes as C
from ctypes import wintypes as W
from queue import SimpleQueue,Empty
from threading import Event,Thread

KEYS={1:('PgUp',0x21),2:('PgDn',0x22),3:('H',0x48),4:('B',0x42)}
USER=C.windll.user32
WM_HOTKEY=0x0312
MODIFIERS=0x4000|0x0002|0x0001  # no repeat + Ctrl + Alt

class Hotkeys:
    def __init__(self):
        self.events=SimpleQueue()
        self.done=Event()
        self.ready=Event()
        self.missing=[]
        self.thread=Thread(target=self.run,daemon=True)
        self.thread.start()
        self.ready.wait(.5)

    def run(self):
        registered=[]
        try:
            msg=W.MSG()
            for idx,(name,key) in KEYS.items():
                if USER.RegisterHotKey(None,idx,MODIFIERS,key):
                    registered.append(idx)
                else:self.missing.append(name)
            self.ready.set()
            while not self.done.wait(.025):
                while USER.PeekMessageW(C.byref(msg),None,WM_HOTKEY,WM_HOTKEY,1):
                    if msg.message==WM_HOTKEY and msg.wParam in registered:
                        self.events.put(msg.wParam)
        finally:
            for idx in registered:USER.UnregisterHotKey(None,idx)

    def poll(self):
        while True:
            try:yield self.events.get_nowait()
            except Empty:return

    def stop(self):
        self.done.set()
        self.thread.join(timeout=1)

