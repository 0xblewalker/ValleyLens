import unittest
from unittest.mock import patch
import numpy as np
import brush
import blueprint as bp
from lattice import project

class TestBrush(unittest.TestCase):
    def test_snap_and_switch(self):
        b=brush.Brush()
        M=np.array([[60.,0,100],[0,60.,100],[0,0,1.]])
        center=np.array([130.,115.])
        radius=np.array([.48,.49])
        with patch('brush.measure',side_effect=lambda im,p:(center,project(np.linalg.inv(p),[center])[0],radius)):
            for x in [0,1,0]:
                b.request()
                self.assertIsNone(b.check(None,M))
                M=b.check(None,M)
                np.testing.assert_allclose(project(M,[[x,0]])[0],center,atol=.001)
                groups=[(np.array([[x==0,x==1]]),bp.WATER,False)]
                q=bp.polygons(groups,M,(720,1280),b.radius)[0][1]
                np.testing.assert_allclose(np.ptp(q,axis=0),120*radius,atol=.001)
                np.testing.assert_allclose(q.mean(0),center,atol=.001)

    def test_no_brush(self):
        b=brush.Brush()
        b.request()
        self.assertIsNone(b.check(np.zeros((300,300,3),np.uint8),np.eye(3)))
        self.assertIsNone(b.radius)
        self.assertIsNone(b.pending)

    def test_moving(self):
        b=brush.Brush()
        b.request()
        with patch('brush.measure',side_effect=[(np.array([x,100]),np.ones(2),np.ones(2)*.48) for x in [100,120]]):
            for _ in range(2):self.assertIsNone(b.check(None,np.eye(3)))
        self.assertIsNone(b.radius)

class AutoWhiteTest(unittest.TestCase):
    def test_two_stops_with_plaza_lock(self):
        from vision import Follow
        import blueprint as bp
        img=np.random.default_rng(3).integers(0,255,(720,1280,3),dtype=np.uint8)
        H=np.array([[40.,0,640-102*40],[0,40.,360-87*40],[0,0,1.]])
        t=Follow(img,H)
        t.locked=True
        t.shore_edges=bp.boundary('hexia')
        t.shore_status='???????'
        cells=[[98,93],[115,85]]
        targets=project(H,cells)+[[15,5],[6,6]]
        for goal in targets:
            with patch('brush.measure',side_effect=lambda im,P:(goal,project(np.linalg.inv(P),[goal])[0],None)):
                t.since_grid=10
                old=t.M.copy()
                np.testing.assert_allclose(t.step(img),old,atol=.001)
                t.step(img)
        np.testing.assert_allclose(project(t.M,cells),targets,atol=.01)
        t.clear_pending()
        self.assertIsNone(t.white_anchor)

    def test_half_cell_is_ambiguous(self):
        from vision import Follow
        img=np.zeros((720,1280,3),np.uint8)
        H=np.diag([40.,40.,1.])
        t=Follow(img,H)
        with patch('brush.measure',return_value=(np.array([418,400]),np.array([10.48,10]),None)):
            for _ in range(3):self.assertIs(t.white_fix(img,H)[0],H)
        self.assertIsNone(t.white_anchor)

    def test_ground_without_brush(self):
        from lattice import locked_grid
        H=np.diag([40.,40.,1.])
        pts=project(H,np.indices((4,4)).reshape(2,-1).T+[10.68,10.57])
        with patch('lattice.corners',return_value=pts):
            _,offset,_=locked_grid(np.zeros((720,1280,3),np.uint8),H)
            np.testing.assert_allclose(offset,[-.18,-.07],atol=.001)
