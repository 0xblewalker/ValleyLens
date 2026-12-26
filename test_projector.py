"""Run with python -m unittest discover -v on Windows."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
import numpy as np
import blueprint as bp
import shore_lock
from unittest.mock import patch
from lattice import locked_grid
from collections import Counter

class ProjectorTest(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/'plan.json'

    def read(self,template='hexia',cells='3400*_,t2:0,t1:1,t2:3,t1:6,t1:1:EEEF:P:B0,20255*_'):
        self.path.write_text(json.dumps(dict(format='petitmaker.map',templateId=template,
                                             version=3,cells=cells)),encoding='utf-8-sig')
        return bp.load(self.path)

    def test_layers(self):
        for island in bp.ISLANDS:
            plan=self.read(island)
            self.assertEqual(plan[0],island)
            self.assertEqual(plan[1].max(),6)
            self.assertEqual(plan[2].sum(),2)
            for mode,count in zip(bp.MODES,[4,2,3,1,2]):
                groups=bp.layers(plan,mode,3)
                self.assertEqual(np.logical_or.reduce([m for m,c,f in groups]).sum(),count)
            M=np.array([[42.,0,-800],[0,42,-750],[0,0,1]])
            self.assertEqual(len(bp.polygons(bp.layers(plan,bp.MODES[0],0),M,(600,800))),5)

    def test_water_footprint(self):
        M=np.array([[60.,0,100],[0,60.,100],[0,0,1.]])
        plan=('hexia',np.array([[0,2]]),np.array([[True,False]]))
        for mode in ('全岛分色','只看水体','本层顶面'):
            groups=bp.layers(plan,mode,0)
            shapes=bp.polygons(groups,M,(720,1280))
            water,=[(q,f) for color,q,f in shapes if color==bp.WATER]
            q,filled=water
            np.testing.assert_allclose(q.mean(0),[100,100],atol=.001)
            np.testing.assert_allclose(np.ptp(q,axis=0),[50.4,50.4],atol=.001)
            self.assertEqual(filled,mode=='只看水体')
            for color,hill,_ in shapes:
                if color!=bp.WATER:
                    np.testing.assert_allclose(np.ptp(hill,axis=0),[52.8,52.8],atol=.001)

    def test_validation(self):
        for cells in ('999999999*_','23660*t1:10','0*_,23660*_','t1:2','23661*_','23660*?'):
            with self.assertRaises(ValueError):self.read(cells=cells)
        with self.assertRaises(ValueError):self.read('unknown')

    def test_ten_layers(self):
        plan=self.read('tafa','3400*_,t2:0,t1:7,t1:8,t2:9,20256*_')
        self.assertEqual(len(set(bp.COLORS)),10)
        for n in (0,7,8,9):
            groups=bp.layers(plan,'本层顶面',n)
            self.assertEqual(np.logical_or.reduce([m for m,c,f in groups]).sum(),1)
        self.assertEqual(bp.layers(plan,'逐层堆山',7)[0][0].sum(),3)
        self.assertEqual(bp.layers(plan,'逐层堆山',9)[0][0].sum(),1)

    def test_excel(self):
        from zipfile import ZipFile
        path=self.path.with_suffix('.xlsx')
        meta=dict(format='petitmaker-terrain',version=1,planet='tafa',x=-1,y=-1,
                  columns=3,rows=2,sheet='地图',grid='B6')
        with ZipFile(path,'w') as z:
            z.writestr('xl/workbook.xml','<workbook xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets><sheet name="地图" r:id="a"/><sheet name="信息" r:id="b"/></sheets></workbook>')
            z.writestr('xl/_rels/workbook.xml.rels','<Relationships>'+''.join(
                f'<Relationship Id="{k}" Type="test/worksheet" Target="worksheets/{k}.xml"/>'
                for k in 'ab')+'</Relationships>')
            z.writestr('xl/worksheets/b.xml','<worksheet><sheetData>'+''.join(
                f'<row><c r="A{i}" t="inlineStr"><is><t>{key}</t></is></c><c r="B{i}"><v>{v}</v></c></row>'
                for i,(key,v) in enumerate(meta.items(),1))+'</sheetData></worksheet>')
            z.writestr('xl/sharedStrings.xml','<sst><si><t>~10▼</t></si></sst>')
            z.writestr('xl/worksheets/a.xml','<worksheet><sheetData><row><c r="B7"><v>8</v></c><c r="C7" t="s"><v>0</v></c><c r="D7"><v>2</v></c></row></sheetData></worksheet>')
        island,h,w=bp.load(path)
        self.assertEqual(island,'tafa')
        self.assertEqual(h[0,:2].tolist(),[9,1])
        self.assertEqual((h.sum(),w.sum(),w[0,0]),(10,1,True))
        path.write_bytes(b'not an excel file')
        with self.assertRaises(ValueError):bp.load(path)

    def test_boundary(self):
        for island,n in [('hexia',564),('tafa',568)]:
            edges=bp.boundary(island)
            self.assertEqual(len(edges),n)
            degree=Counter(map(tuple,edges.reshape(-1,2)))
            self.assertEqual(set(degree.values()),{2})
            frame=np.zeros((600,900,3),np.uint8)
            with self.assertRaises(ValueError):shore_lock.match(frame,edges)

    def test_tafa_northeast_steps(self):
        # Player screenshot: east one, south two, then east onto the long side.
        tafa=set(map(tuple,bp.boundary('tafa')))
        hexia=set(map(tuple,bp.boundary('hexia')))
        inset={(153,9,153,10),(153,10,153,11),(153,11,154,11)}
        old={(153,9,154,9),(154,9,154,10),(154,10,154,11)}
        self.assertTrue(inset<=tafa and old<=hexia)
        self.assertFalse((old & tafa) or (inset & hexia))
        self.assertTrue({(152,9,153,9),(154,11,154,12)}<=tafa & hexia)

    def test_placement_grid(self):
        pts=np.indices((6,6)).reshape(2,-1).T*40.
        with patch('lattice.corners',return_value=pts+[2,4]):
            self.assertIsNone(locked_grid(np.zeros((600,900,3)),np.diag([40.,40.,1.])))

    def test_recovery_grid(self):
        from vision import recovery_grid
        from lattice import shift
        M=np.diag([40.,40.,1.])
        img=np.zeros((600,900,3),np.uint8)
        for origin in ([10,10],[10.5,10.5],[10,10.5]):
            grid=(shift(M,-np.array(origin)),np.array([10.5,10.5]),20)
            with patch('vision.lattice',return_value=grid):
                pose=recovery_grid(img,M)
                self.assertEqual(np.allclose(pose,M),origin[0]==origin[1])

    def test_zoom_confirmation(self):
        from app import App
        from ground import zoom
        M=np.diag([40.,40.,1.])
        shape=(600,900,3)
        self.assertTrue(App.agrees(M,M,shape))
        self.assertFalse(App.agrees(M,zoom(M,1.08,[450,300]),shape))

    def test_session(self):
        import tkinter as tk
        from app import App
        from unittest.mock import Mock
        from time import monotonic
        root=tk.Tk()
        root.withdraw()
        app=App(root)
        self.addCleanup(app.close)
        self.read()
        app.open(self.path)
        original=app.plan
        app.stream=stream=Mock()
        app.feed=feed=Mock()
        app.keys[9].invoke()
        self.assertIn('无目标',app.caption)
        self.assertIs(app.stream,stream)
        app.planets['tafa'].invoke()
        stream.stop.assert_called_once()
        feed.stop.assert_called_once()
        self.assertIn('沿用禾夏',app.caption)
        self.read('tafa')
        app.open(self.path)
        self.assertNotIn('沿用',app.caption)
        app.planets['hexia'].invoke()
        self.assertIs(app.plan,original)
        self.path.write_text('bad json')
        app.try_open(self.path)
        self.assertIs(app.plan,original)
        app.feed=Mock(closed=False,latest=(monotonic(),np.zeros((720,1280,3),np.uint8)))
        app.size=(600,900,3)
        app.tick()
        self.assertIsNone(app.feed)
        self.assertIn('尺寸',app.status.get())

    def test_preview(self):
        import tkinter as tk
        from app import App
        from unittest.mock import Mock
        from time import monotonic
        root=tk.Tk()
        root.withdraw()
        app=App(root)
        self.addCleanup(app.close)
        app.views[True].invoke()
        self.read()
        app.open(self.path)
        image=np.zeros((720,1280,3),np.uint8)
        M=np.array([[40.,0.,-200],[0.,40.,-460],[0.,0.,1.]])
        app.feed=feed=Mock(closed=False,latest=(monotonic(),image),mismatch=False)
        feed.bounds.return_value=None
        app.size=None
        app.grid.set(True)
        app.stream=stream=Mock(result=(monotonic(),image,M,None))
        app.update()
        self.assertEqual((app.preview.photo.width(),app.preview.photo.height()),(507,285))
        self.assertIn('已对齐',app.readout.get())
        app.views[False].invoke()
        self.assertIsNone(app.preview.photo)
        app.keys[1].invoke()
        app.views[True].invoke()
        self.assertIs(stream,app.stream)
        app.toggle_overlay()
        app.preview.next=0
        app.update()
        self.assertIn('已隐藏',app.readout.get())
        app.toggle_overlay()
        stream.result=(monotonic(),image,None,'lost')
        app.preview.next=0
        app.update()
        self.assertIn('等待跟踪',app.readout.get())
        app.stop()
        self.assertIsNone(app.preview.photo)
        feed.stop.assert_called_once()

    def test_capture_fallback(self):
        from unittest.mock import MagicMock
        from types import SimpleNamespace
        import screen
        captures=[MagicMock() for _ in range(3)]
        for index,cap in enumerate(captures):
            cap.event.side_effect=lambda f,owner=cap:setattr(owner,f.__name__,f)
            if index<2:
                cap.start_free_threaded.side_effect=RuntimeError('Capture session threw an exception: Graphics capture error: Setting is not supported')
        with patch('screen.game',return_value=456),patch('screen.WindowsCapture',side_effect=captures) as create,patch('screen.sys.getwindowsversion',return_value=SimpleNamespace(build=26100)):
            f=screen.Feed()
            self.assertEqual([c.kwargs['minimum_update_interval'] for c in create.call_args_list],[50,None,None])
            self.assertEqual([c.kwargs['cursor_capture'] for c in create.call_args_list],[False,False,None])
            self.assertTrue(all(c.kwargs['window_hwnd']==456 for c in create.call_args_list))
            captures[0].on_closed()
            self.assertFalse(f.closed)
            self.assertEqual(len(f.attempts),2)
            frame=SimpleNamespace(frame_buffer=np.zeros((30,30,4),np.uint8))
            with patch('screen.monotonic',side_effect=[1,1.02,1.06]):
                captures[2].on_frame_arrived(frame,None)
                captures[2].on_frame_arrived(frame,None)
                self.assertEqual(f.latest[0],1)
                captures[2].on_frame_arrived(frame,None)
                self.assertEqual(f.latest[0],1.06)
            f.stop()

    def test_capture_denied(self):
        import screen
        from app import report
        message='Capture session threw an exception: Graphics capture error: Access denied (0x80070005)'
        with patch('screen.game',return_value=456),patch('screen.WindowsCapture',side_effect=RuntimeError(message)) as create:
            with self.assertRaisesRegex(RuntimeError,'80070005'):screen.Feed()
            self.assertEqual(create.call_count,1)
        result=report('test',message+'\nUID: 123456789\nC:\\Users\\example\\demo.xlsx')
        self.assertIn('80070005',result)
        self.assertNotIn('123456789',result)
        self.assertNotIn('example',result)

    def test_no_frames(self):
        from app import App
        from unittest.mock import Mock
        from time import monotonic
        app=App.__new__(App)
        app.hotkeys=None
        app.feed=Mock(closed=False,latest=None)
        app.started=monotonic()-10
        with self.assertRaisesRegex(ValueError,'没有收到'):app.update()

    def test_shortcuts_and_alpha(self):
        import tkinter as tk
        from app import App
        from unittest.mock import Mock
        root=tk.Tk()
        root.withdraw()
        app=App(root)
        self.addCleanup(app.close)
        self.read()
        app.open(self.path)
        for value in (0,24,70,85):
            app.transparency(value)
            self.assertAlmostEqual(app.glass.win.attributes('-alpha'),1-value/100,places=2)
        app.feed=Mock()
        app.hotkeys=keys=Mock()
        app.stream=stream=Mock()
        app.select_level(8)
        app.shortcut(1)
        app.shortcut(1)
        self.assertEqual(app.level,9)
        app.shortcut(3)
        self.assertTrue(app.hidden)
        app.shortcut(2)
        self.assertEqual(app.level,8)
        app.shortcut(3)
        self.assertFalse(app.hidden)
        self.assertIs(stream,app.stream)
        app.select('逐层堆山')
        for _ in range(10):app.shortcut(2)
        self.assertEqual((app.level,app.mode),(1,'逐层堆山'))
        app.stop()
        keys.stop.assert_called_once()
        app.shortcut(1)
        self.assertEqual(app.level,1)

if __name__=='__main__':unittest.main()

