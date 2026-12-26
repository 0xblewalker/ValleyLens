import tkinter as tk
import unittest
from concurrent.futures import Future
from time import monotonic,sleep
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from linked import footprint,drag_cells
from app import App
from vision import Follow
from screen import MotionStream
from lattice import project
from ground import translate
import blueprint as bp

class LinkedTest(unittest.TestCase):
    def setUp(self):
        self.img=np.random.default_rng(70).integers(0,255,(540,960,3),dtype=np.uint8)
        self.M=np.array([[32.,.3,-1800],[-.25,32.,-990],[0.,0.,1.]])

    def test_view_and_drag(self):
        view=footprint(self.M,self.img.shape)
        np.testing.assert_allclose(project(self.M,view),[[0,0],[960,0],[960,540],[0,540]],atol=.001)
        a,b=project(self.M,[[60,40],[61,38]])
        np.testing.assert_equal(drag_cells(self.M,a,b),[1,-2])
        np.testing.assert_allclose(project(translate(self.M,[1,-2]),[[60,40]])[0],b,atol=.001)

    def test_manual_and_stale(self):
        t=Follow(self.img,self.M)
        t.locked=True
        t.memory.pin(t.ref,self.M,t.origin+[10,5])
        with self.assertRaises(ValueError):t.commit_drag(self.img,translate(self.M,[1,0]),[1,0])
        with self.assertRaises(ValueError):t.commit_drag(self.img,self.M,[0,4])
        np.testing.assert_array_equal(t.M,self.M)
        out,ok=t.commit_drag(self.img,self.M,[-2,1])
        self.assertTrue(ok)
        self.assertEqual(len(t.memory.fixed),2)
        for _ in range(10):np.testing.assert_allclose(t.step(self.img),out)
        self.assertTrue(t.manual_hold)
        t.step(np.roll(self.img,6,axis=1))
        self.assertFalse(t.manual_hold)

    def test_worker(self):
        t=Follow(self.img,self.M)
        feed=SimpleNamespace(latest=None)
        s=MotionStream(feed,t)
        self.addCleanup(s.stop)
        f=s.adjust(self.M,[1,0])
        feed.latest=monotonic(),self.img
        self.assertTrue(f.result(4))
        np.testing.assert_allclose(t.M,translate(self.M,[1,0]),atol=.001)
        other=s.adjust(self.M,[0,1])
        feed.latest=monotonic(),self.img
        with self.assertRaises(ValueError):other.result(4)

    def test_window(self):
        root=tk.Tk()
        root.withdraw()
        a=App(root)
        self.addCleanup(a.close)
        a.plan=('hexia',np.zeros((140,169),int),np.zeros((140,169),bool))
        a.plan[2][40:45,65:70]=True
        a.select(bp.MODES[0])
        a.feed=Mock()
        a.stream=Mock(result=(monotonic(),self.img,self.M,None))
        a.link_views()
        v=a.linked
        v.win.withdraw()
        v.win.after_cancel(v.timer)
        v.tick()
        self.assertEqual(len(v.photos),2)
        self.assertEqual(len(v.mini.find_withtag('view')),1)
        v.hover(SimpleNamespace(x=190,y=150))
        for c in v.panes:self.assertEqual(len(c.find_withtag('cell')),3)
        v.press(SimpleNamespace(x=190,y=150))
        v.release(SimpleNamespace(x=224,y=133))
        np.testing.assert_equal(v.offset,[2,-1])
        v.cancel()
        a.stream.adjust.assert_not_called()
        v.nudge([1,0])
        a.stream.adjust.return_value=f=Future()
        v.apply()
        self.assertEqual(a.stream.adjust.call_count,1)
        f.set_result(True)
        v.win.after_cancel(v.timer)
        v.tick()
        self.assertIsNone(v.draft)
        a.stop()
        self.assertIsNone(a.linked)

    def test_pin_switch_and_focus(self):
        from unittest.mock import patch
        import screen
        root=tk.Tk()
        root.withdraw()
        a=App(root)
        self.addCleanup(a.close)
        a.plan=('hexia',np.zeros((140,169),int),np.zeros((140,169),bool))
        a.feed=Mock(hwnd=77)
        a.link_views()
        v=a.linked
        v.win.withdraw()
        self.assertTrue(a.pin_preview.get())
        with patch('screen.u') as u,patch.object(v.win,'winfo_viewable',return_value=True):
            u.GetForegroundWindow.return_value=77
            u.GetParent.return_value=88
            u.IsIconic.return_value=False
            v.keep_above_game()
            self.assertEqual(u.SetWindowPos.call_count,1)
            self.assertTrue(u.SetWindowPos.call_args.args[-1]&0x10)
            v.keep_above_game()
            self.assertEqual(u.SetWindowPos.call_count,1)
            a.glass.raised_at=monotonic()+1
            v.keep_above_game()
            self.assertEqual(u.SetWindowPos.call_count,2)
            v.pin_key.invoke()
            self.assertFalse(a.pin_preview.get())
            v.keep_above_game()
            self.assertEqual(u.SetWindowPos.call_count,2)
            v.pin_key.invoke()
            u.IsIconic.return_value=True
            v.keep_above_game()
            u.IsIconic.return_value=False
            u.GetForegroundWindow.return_value=99
            v.keep_above_game()
            self.assertEqual(u.SetWindowPos.call_count,2)
        v.pin_key.invoke()
        v.close()
        a.link_views()
        a.linked.win.withdraw()
        self.assertFalse(a.pin_preview.get())
